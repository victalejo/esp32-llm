#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_random.h"
#include "esp_timer.h"

#include "llama2.h"
#include "model_image.h"
#include "parallel.h"
#include "pyrun.h"
#include "web.h"

static const char *TAG = "llm";

// The KV cache (int8, n_layers * seq_len * kv_dim * 2 bytes plus scales) is
// what runs out of RAM first; cap the context length here.
#define MAX_SEQ_LEN 256
#define KV_INT8 1
// MicroPython, to check generated code: heap and stack of its task, limits per run
#define PY_HEAP_BYTES (16 * 1024)
#define PY_STACK_BYTES (10 * 1024)
#define PY_MAX_STEPS 100000
#define PY_TIMEOUT_MS 500
// boot demo, greedy so it can be compared with test/run_host_test.sh
#define GEN_STEPS 120
#define PROMPT "Había una vez"

static Transformer transformer;
static Tokenizer tokenizer;

static const void *map_model_image(const esp_partition_t *part, const model_image_header_t **out_header)
{
    const void *ptr;
    esp_partition_mmap_handle_t handle;
    model_image_header_t header;

    // read the header first so we only map as much flash as the image needs
    if (esp_partition_read(part, 0, &header, sizeof(header)) != ESP_OK) {
        ESP_LOGE(TAG, "cannot read model header");
        return NULL;
    }
    if (header.magic != MODEL_IMAGE_MAGIC || header.version != MODEL_IMAGE_VERSION) {
        ESP_LOGE(TAG, "no model image in partition (magic 0x%08lx); flash one with tools/flash_model.sh",
                 (unsigned long)header.magic);
        return NULL;
    }
    if (header.total_size > part->size
        || header.checkpoint_offset + header.checkpoint_size > header.total_size
        || header.tokenizer_offset + header.tokenizer_size > header.total_size) {
        ESP_LOGE(TAG, "corrupt model header");
        return NULL;
    }
    if (esp_partition_mmap(part, 0, header.total_size, ESP_PARTITION_MMAP_DATA, &ptr, &handle) != ESP_OK) {
        ESP_LOGE(TAG, "cannot mmap %lu bytes of model", (unsigned long)header.total_size);
        return NULL;
    }
    *out_header = ptr;
    return ptr;
}

// skip raw bytes that are control codes
static int printable(const char *piece)
{
    if (piece == NULL || piece[0] == '\0') {
        return 0;
    }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        return isprint(byte_val) || isspace(byte_val);
    }
    return 1;
}

// receives each printable piece; returns nonzero to stop
typedef int (*emit_fn)(void *ctx, const char *piece);

// Runs the prompt and samples up to steps positions (prompt included, as in
// llama2.c); temperature 0 is greedy. Returns the number of positions run, or
// -1 if the prompt cannot be encoded; *tok_s gets the speed after the first token.
static int generate(const char *prompt, int steps, float temperature, emit_fn emit, void *ctx, float *tok_s)
{
    const Config *c = &transformer.config;
    steps = steps < 1 ? 1 : steps > c->seq_len ? c->seq_len : steps;
    int *prompt_tokens = malloc((strlen(prompt) + 3) * sizeof(int));
    int num_prompt_tokens = 0;
    if (prompt_tokens == NULL || encode(&tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens) != 0
        || num_prompt_tokens < 1) {
        free(prompt_tokens);
        return -1;
    }
    int64_t start = 0;
    int token = prompt_tokens[0];
    int pos = 0;
    while (pos < steps) {
        float *logits = forward(&transformer, token, pos);
        int next;
        if (pos < num_prompt_tokens - 1) {
            next = prompt_tokens[pos + 1];
        } else if (temperature <= 0.0f) {
            next = sample_argmax(logits, c->vocab_size);
        } else {
            // 24 random bits: every float in [0, 1) this can give is exact
            next = sample_temperature(logits, c->vocab_size, temperature, (esp_random() >> 8) / 16777216.0f);
        }
        pos++;
        if (next == 1) {
            break;
        }
        const char *piece = decode(&tokenizer, token, next);
        token = next;
        if (start == 0) {
            start = esp_timer_get_time();
        }
        if (printable(piece) && emit(ctx, piece) != 0) {
            break;
        }
    }
    int64_t end = esp_timer_get_time();
    *tok_s = pos > 1 && end > start ? (pos - 1) / ((end - start) / 1e6f) : 0.0f;
    free(prompt_tokens);
    return pos;
}

static int emit_stdout(void *ctx, const char *piece)
{
    (void)ctx;
    fputs(piece, stdout);
    fflush(stdout);
    return 0;
}

static int emit_web(void *ctx, const char *piece)
{
    return web_send(ctx, piece, strlen(piece));
}

// Checks the checker: each case must end the way it says, and the board must
// keep running whatever the code does.
static void pyrun_selftest(void)
{
    static const struct {
        pyrun_result_t expected;
        const char *source;
    } cases[] = {
        {PYRUN_PASS, "def suma_pares(xs):\n    return sum(x for x in xs if x % 2 == 0)\n"
                     "assert suma_pares([1, 2, 3, 4]) == 6\nassert suma_pares([]) == 0\n"},
        {PYRUN_FAIL, "def mayor(a, b):\n    return a if a < b else b\nassert mayor(2, 5) == 5\n"},
        {PYRUN_ERROR, "def f(:\n    pass\n"},
        {PYRUN_ERROR, "def f(x):\n    return y\nf(1)\n"},
        {PYRUN_STEPS, "while True:\n    pass\n"},
        // the abort unwinds past a bare except
        {PYRUN_STEPS, "while True:\n    try:\n        while True:\n            pass\n    except:\n        pass\n"},
        {PYRUN_TIMEOUT, "sum(range(10 ** 9))\n"}, // inside a built-in: the task is deleted
        {PYRUN_PASS, "assert [x * x for x in range(4)] == [0, 1, 4, 9]\n"}, // and a new one works
        {PYRUN_NOMEM, "x = 'a' * 10 ** 7\n"},
        {PYRUN_PASS, "assert len('canción') == 7\nassert 2 ** 100 == 1267650600228229401496703205376\n"
                     "assert 0.1 + 0.2 == 0.30000000000000004\nassert f'{7:03d}' == '007'\n"
                     "assert sorted({'b': 1, 'a': 2}) == ['a', 'b']\nassert 'a,b'.split(',') == ['a', 'b']\n"},
        // The compiler recurses per level of nesting and never checks the stack:
        // pyrun refuses code nested deeper than its limit before compiling it.
        {PYRUN_PASS, "x = [[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]\n"},
        {PYRUN_ERROR, "x = [[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]\n"},
        {PYRUN_PASS, "x = abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(1))))))))))))))))))))\n"},
        {PYRUN_ERROR, "x = abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(1))))))))))))))))))))))))))))))\n"},
        // recursion: a loop-free program is cut by the step budget, a deep one by
        // the stack check; the ValueError reports how deep it got
        {PYRUN_PASS, "def f(n):\n    return 0 if n == 0 else 1 + f(n - 1)\nassert f(20) == 20\n"},
        {PYRUN_STEPS, "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\nfib(25)\n"},
        {PYRUN_ERROR, "d = 0\ndef f(n):\n    global d\n    d = n\n    f(n + 1)\ntry:\n    f(1)\nexcept RuntimeError:\n    raise ValueError(d)\n"},
    };
    int ok = 0, n = sizeof(cases) / sizeof(cases[0]);
    for (int i = 0; i < n; i++) {
        pyrun_report_t r;
        pyrun_result_t got = pyrun(cases[i].source, PY_MAX_STEPS, PY_TIMEOUT_MS, &r);
        ok += got == cases[i].expected;
        ESP_LOGI(TAG, "pyrun case %d: %s (expected %s), %u steps, %lld us, heap %u, stack free %u %s", i,
                 pyrun_result_name(got), pyrun_result_name(cases[i].expected), r.steps, (long long)r.time_us,
                 (unsigned)r.heap_used, (unsigned)r.stack_free, r.message);
    }
    ESP_LOGI(TAG, "pyrun self-test: %d/%d as expected, free heap %u, lowest %u", ok, n,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT),
             (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_8BIT));
}

static void serve_web(void)
{
    QueueHandle_t jobs = xQueueCreate(1, sizeof(web_job_t *));
    if (jobs == NULL || web_start(jobs) != 0) {
        return;
    }
    ESP_LOGI(TAG, "web up, free heap: %u, largest block: %u", (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT),
             (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
    pyrun_selftest(); // with the model loaded and Wi-Fi up
    for (;;) {
        web_job_t *job;
        xQueueReceive(jobs, &job, portMAX_DELAY);
        float tok_s;
        int n = generate(job->prompt, job->steps, job->temperature, emit_web, job, &tok_s);
        char stats[64];
        // 0x1e never appears in the text: printable() drops control bytes
        int len = snprintf(stats, sizeof(stats), "\x1e{\"tokens\":%d,\"tok_s\":%.2f}\n", n, tok_s);
        web_send(job, stats, len);
        ESP_LOGI(TAG, "web: %d tokens, %.2f tok/s, temperature %.2f, lowest free heap so far %u", n, tok_s,
                 job->temperature, (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_8BIT));
        web_job_done(job);
    }
}

void app_main(void)
{
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "model");
    if (part == NULL) {
        ESP_LOGE(TAG, "model partition not found");
        return;
    }
    const model_image_header_t *header;
    const uint8_t *image = map_model_image(part, &header);
    if (image == NULL) {
        return;
    }

    if (parallel_init() != 0) {
        ESP_LOGW(TAG, "no worker on the second core, running single-core");
    }
    size_t heap_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    if (build_transformer(&transformer, image + header->checkpoint_offset, header->checkpoint_format, MAX_SEQ_LEN,
                          KV_INT8) != 0) {
        ESP_LOGE(TAG, "out of memory for run state");
        return;
    }
    if (pyrun_init(PY_HEAP_BYTES, PY_STACK_BYTES) != 0) {
        ESP_LOGE(TAG, "out of memory for the Python checker");
        return;
    }
    const Config *c = &transformer.config;
    if (build_tokenizer(&tokenizer, image + header->tokenizer_offset, c->vocab_size) != 0) {
        ESP_LOGE(TAG, "bad tokenizer in model image");
        return;
    }
    ESP_LOGI(TAG, "dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq=%d",
             c->dim, c->hidden_dim, c->n_layers, c->n_heads, c->n_kv_heads, c->vocab_size, c->seq_len);
    ESP_LOGI(TAG, "heap used by model: %u bytes, free: %u, largest block: %u",
             (unsigned)(heap_before - heap_caps_get_free_size(MALLOC_CAP_8BIT)),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT),
             (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));

    printf("\n----- BEGIN OUTPUT -----\n");
    float tok_s;
    int n = generate(PROMPT, GEN_STEPS, 0.0f, emit_stdout, NULL, &tok_s);
    printf("\n----- END OUTPUT -----\n");
    if (n < 0) {
        ESP_LOGE(TAG, "cannot encode prompt");
        return;
    }
    ESP_LOGI(TAG, "%d tokens, %.2f tok/s", n, tok_s);

    serve_web();
}
