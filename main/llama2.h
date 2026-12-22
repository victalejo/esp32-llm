// Inference for Llama-2 style transformers on the ESP32.
// Ported from llama2.c by Andrej Karpathy (MIT, see LICENSE.llama2c).
#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
} Config;

typedef enum {
    CHECKPOINT_F32 = 0, // llama2.c checkpoint, fp32 weights
    CHECKPOINT_Q8 = 1,  // int8 weights with one fp32 scale per row (tools/pack_model.py)
    CHECKPOINT_Q4 = 2,  // int4 weights with one fp16 scale per group of Q4_GROUP (tools/pack_model.py)
} CheckpointFormat;

// int4 rows: cols / Q4_GROUP fp16 scales, then cols / 2 bytes of weights + 8 (low nibble first)
#define Q4_GROUP 32
#define Q4_ROW_BYTES(cols) ((cols) / Q4_GROUP * 2 + (cols) / 2)

// A stack of row-major matrices: fp32 (f), int8 with per-row scales (q, s)
// or int4 rows with per-group scales (q4).
typedef struct {
    const float *f;
    const int8_t *q;
    const float *s;
    const uint8_t *q4;
} Matrix;

typedef struct {
    Matrix token_embedding_table;  // (vocab_size, dim)
    const float *rms_att_weight;   // (layer, dim)
    const float *rms_ffn_weight;   // (layer, dim)
    Matrix wq;                     // (layer, dim, n_heads * head_size)
    Matrix wk;                     // (layer, dim, n_kv_heads * head_size)
    Matrix wv;                     // (layer, dim, n_kv_heads * head_size)
    Matrix wo;                     // (layer, n_heads * head_size, dim)
    Matrix w1;                     // (layer, hidden_dim, dim)
    Matrix w2;                     // (layer, dim, hidden_dim)
    Matrix w3;                     // (layer, hidden_dim, dim)
    const float *rms_final_weight; // (dim,)
    Matrix wcls;
} TransformerWeights;

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
    float *rope;        // (head_size,) cos/sin pairs for the current position
    int n_layers;
    int kv_int8;        // which KV cache below is in use
    // fp32 KV cache: (layer, seq_len, kv_dim)
    float *key_cache;
    float *value_cache;
    // int8 KV cache, per layer: values (seq_len, kv_dim), scales (seq_len, n_kv_heads)
    int8_t **key_q, **value_q;
    float **key_s, **value_s;
    float *kbuf, *vbuf; // (kv_dim,) current key/value before quantization
    // matmul input as int8 per group of Q4_GROUP, for int4 weights: values (held in
    // int16 and ordered for dot_q4_group()), scales, sums
    int16_t *xq;
    float *xq_scale;
    int32_t *xq_sum;
} RunState;

typedef struct {
    Config config; // seq_len is capped to what fits in RAM
    TransformerWeights weights;
    RunState state;
} Transformer;

// Used in place from the model image (flash), so it takes no RAM: see
// build_tokenizer() and tools/pack_model.py for the layout.
typedef struct {
    const char *strings;        // NUL-terminated pieces
    const uint32_t *offsets;    // piece i is strings + offsets[i]
    const float *vocab_scores;
    const uint16_t *sorted_ids; // piece ids in strcmp() order of their pieces
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512];
} Tokenizer;

// checkpoint points to a checkpoint in the given format, typically
// memory-mapped from flash. kv_int8 stores the KV cache as int8 with one
// scale per head (4x less RAM). Returns 0 on success.
int build_transformer(Transformer *t, const void *checkpoint, CheckpointFormat format, int max_seq_len,
                      int kv_int8);
void free_transformer(Transformer *t);
float *forward(Transformer *t, int token, int pos);
// Nothing in the run state outlives a sequence: forward() at position pos
// writes the KV cache there before it reads positions 0..pos, and rewrites
// its scratch rows every call. Lists the large buffers (KV cache blocks,
// attention scores, logits) so they can be lent out while no sequence runs,
// i.e. until the next forward() at position 0. Fills up to max entries;
// returns how many.
int transformer_idle_buffers(const Transformer *t, void **ptrs, size_t *bytes, int max);

// data points to a llama2.c tokenizer .bin image. Returns 0 on success.
// data must be 4-byte aligned. Returns 0 on success.
int build_tokenizer(Tokenizer *t, const void *data, int vocab_size);
void free_tokenizer(Tokenizer *t);
const char *decode(Tokenizer *t, int prev_token, int token);
// tokens must hold strlen(text) + 3 entries. Returns 0 on success.
int encode(Tokenizer *t, const char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens);

int sample_argmax(const float *probabilities, int n);
// Draws from softmax(logits / temperature) with coin uniform in [0, 1).
// Overwrites logits with the probabilities.
int sample_temperature(float *logits, int n, float temperature, float coin);
