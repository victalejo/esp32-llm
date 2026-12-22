#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_timer.h"

#include "llama2.h"
#include "model_image.h"
#include "parallel.h"

static const char *TAG = "llm";

// The KV cache (int8, n_layers * seq_len * kv_dim * 2 bytes plus scales) is
// what runs out of RAM first; cap the context length here.
#define MAX_SEQ_LEN 256
#define KV_INT8 1
#define GEN_STEPS 120
#define PROMPT "Once upon a time"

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

static void print_piece(const char *piece)
{
    // skip raw bytes that are control codes
    if (piece == NULL || piece[0] == '\0') {
        return;
    }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return;
        }
    }
    fputs(piece, stdout);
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
    static Transformer transformer;
    static Tokenizer tokenizer;
    if (build_transformer(&transformer, image + header->checkpoint_offset, header->checkpoint_format, MAX_SEQ_LEN,
                          KV_INT8) != 0) {
        ESP_LOGE(TAG, "out of memory for run state");
        return;
    }
    const Config *c = &transformer.config;
    if (build_tokenizer(&tokenizer, image + header->tokenizer_offset, c->vocab_size) != 0) {
        ESP_LOGE(TAG, "out of memory for tokenizer");
        return;
    }
    ESP_LOGI(TAG, "dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq=%d",
             c->dim, c->hidden_dim, c->n_layers, c->n_heads, c->n_kv_heads, c->vocab_size, c->seq_len);
    ESP_LOGI(TAG, "heap used by model: %u bytes, free: %u, largest block: %u",
             (unsigned)(heap_before - heap_caps_get_free_size(MALLOC_CAP_8BIT)),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT),
             (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));

    int steps = GEN_STEPS < c->seq_len ? GEN_STEPS : c->seq_len;
    int *prompt_tokens = malloc((strlen(PROMPT) + 3) * sizeof(int));
    int num_prompt_tokens = 0;
    if (prompt_tokens == NULL || encode(&tokenizer, PROMPT, 1, 0, prompt_tokens, &num_prompt_tokens) != 0
        || num_prompt_tokens < 1) {
        ESP_LOGE(TAG, "cannot encode prompt");
        return;
    }

    // same loop as llama2.c generate() with greedy sampling (temperature 0)
    printf("\n----- BEGIN OUTPUT -----\n");
    int64_t start = 0;
    int token = prompt_tokens[0];
    int pos = 0;
    while (pos < steps) {
        float *logits = forward(&transformer, token, pos);
        int next = pos < num_prompt_tokens - 1 ? prompt_tokens[pos + 1] : sample_argmax(logits, c->vocab_size);
        pos++;
        if (next == 1) {
            break;
        }
        print_piece(decode(&tokenizer, token, next));
        fflush(stdout);
        token = next;
        if (start == 0) {
            start = esp_timer_get_time();
        }
    }
    int64_t end = esp_timer_get_time();
    printf("\n----- END OUTPUT -----\n");
    if (pos > 1) {
        ESP_LOGI(TAG, "%d tokens, %.2f tok/s", pos, (pos - 1) / ((end - start) / 1e6));
    }
    free(prompt_tokens);
}
