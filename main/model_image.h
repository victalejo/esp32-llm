// Layout of the image stored in the "model" flash partition.
// Written by tools/pack_model.py; keep both in sync.
#pragma once

#include <stdint.h>

#define MODEL_IMAGE_MAGIC 0x314D4C4C // "LLM1" little endian
#define MODEL_IMAGE_VERSION 2 // 2: tokenizer laid out for build_tokenizer()

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t total_size;       // header + payloads, in bytes
    uint32_t checkpoint_offset; // llama2.c checkpoint (.bin)
    uint32_t checkpoint_size;
    uint32_t tokenizer_offset;  // tokenizer, see build_tokenizer() in llama2.c
    uint32_t tokenizer_size;
    uint32_t checkpoint_format; // CheckpointFormat in llama2.h; 0 = llama2.c fp32
    uint32_t reserved[8];
} model_image_header_t; // 64 bytes

_Static_assert(sizeof(model_image_header_t) == 64, "header must be 64 bytes");
