#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_memory_utils.h"
#include "esp_partition.h"
#include "esp_random.h"
#include "esp_timer.h"

#include "llama2.h"
#include "model_image.h"
#include "parallel.h"
#include "pyrun.h"
#include "pyrun_selftest.h"
#include "web.h"

static const char *TAG = "llm";

// The KV cache (int8, n_layers * seq_len * kv_dim * 2 bytes plus scales) is
// what runs out of RAM first; cap the context length here.
#define MAX_SEQ_LEN 256
#define KV_INT8 1
// MicroPython, to check generated code: heap and stack of its task (lent by
// the model, see init_checker()), limits per run
#define PY_HEAP_BYTES (16 * 1024)
#define PY_STACK_BYTES (10 * 1024)
#define PY_MIN_AREA 1024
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

// Checks run only between two sequences, when the run state holds nothing
// (see transformer_idle_buffers()), so the checker's stack and heap are lent
// from those buffers instead of taking RAM of their own. Only buffers in
// byte-addressable internal RAM will do: not the KV cache blocks in IRAM.
// The stack takes the smallest buffer that holds it, the heap the largest of
// the rest; whatever they leave short is allocated.
static int init_checker(void)
{
    void *ptrs[64];
    size_t bytes[64];
    int n = transformer_idle_buffers(&transformer, ptrs, bytes, sizeof(ptrs) / sizeof(ptrs[0]));
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (esp_ptr_internal(ptrs[i]) && esp_ptr_byte_accessible(ptrs[i]) && bytes[i] >= PY_MIN_AREA) {
            ptrs[m] = ptrs[i];
            bytes[m] = bytes[i];
            m++;
        }
    }
    for (int i = 1; i < m; i++) { // largest first
        for (int j = i; j > 0 && bytes[j] > bytes[j - 1]; j--) {
            void *p = ptrs[j];
            size_t b = bytes[j];
            ptrs[j] = ptrs[j - 1];
            bytes[j] = bytes[j - 1];
            ptrs[j - 1] = p;
            bytes[j - 1] = b;
        }
    }
    size_t stack_bytes = PY_STACK_BYTES + 15; // pyrun_init() aligns the bottom to 16 bytes
    void *stack = NULL;
    int stack_from = -1;
    for (int i = m - 1; i >= 0 && stack == NULL; i--) {
        if (bytes[i] >= stack_bytes) {
            stack = ptrs[i];
            stack_from = i;
        }
    }
    size_t lent = stack != NULL ? stack_bytes : 0;
    if (stack == NULL) {
        stack = heap_caps_malloc(stack_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    }
    pyrun_area_t heap[PYRUN_MAX_HEAP_AREAS];
    int n_heap = 0;
    size_t left = PY_HEAP_BYTES;
    for (int i = 0; i < m && left >= PY_MIN_AREA && n_heap < PYRUN_MAX_HEAP_AREAS - 1; i++) {
        if (i != stack_from) {
            size_t take = bytes[i] < left ? bytes[i] : left;
            heap[n_heap++] = (pyrun_area_t){ptrs[i], take};
            left -= take;
            lent += take;
        }
    }
    if (left >= PY_MIN_AREA) {
        heap[n_heap] = (pyrun_area_t){heap_caps_malloc(left, MALLOC_CAP_8BIT), left};
        if (heap[n_heap].ptr == NULL) {
            return -1;
        }
        n_heap++;
    }
    if (stack == NULL || pyrun_init(heap, n_heap, stack, stack_bytes) != 0) {
        return -1;
    }
    ESP_LOGI(TAG, "python checker: heap of %u bytes in %d areas, %u-byte stack; %u bytes lent by the model",
             (unsigned)(PY_HEAP_BYTES - (left < PY_MIN_AREA ? left : 0)), n_heap, (unsigned)PY_STACK_BYTES,
             (unsigned)lent);
    return 0;
}

// Checks the checker (see pyrun_selftest.h) with the model loaded and Wi-Fi up.
static void pyrun_selftest(void)
{
    int ok = 0, n = sizeof(pyrun_selftest_cases) / sizeof(pyrun_selftest_cases[0]);
    for (int i = 0; i < n; i++) {
        pyrun_report_t r;
        pyrun_result_t got = pyrun(pyrun_selftest_cases[i].source, PY_MAX_STEPS, PY_TIMEOUT_MS, &r);
        ok += got == pyrun_selftest_cases[i].expected;
        ESP_LOGI(TAG, "pyrun case %d: %s (expected %s), %u steps, %lld us, heap %u, stack free %u %s", i,
                 pyrun_result_name(got), pyrun_result_name(pyrun_selftest_cases[i].expected), r.steps, (long long)r.time_us,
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
        if (job->kind == WEB_JOB_CHECK) {
            pyrun_report_t r;
            pyrun(job->text, PY_MAX_STEPS, PY_TIMEOUT_MS, &r);
            char line[256];
            web_send(job, line, pyrun_format_report(&r, line, sizeof(line)));
            web_job_done(job);
            continue;
        }
        float tok_s;
        int n = generate(job->text, job->steps, job->temperature, emit_web, job, &tok_s);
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
    if (init_checker() != 0) {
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
