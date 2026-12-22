// Inference for Llama-2 style transformers on the ESP32.
// Ported from llama2.c by Andrej Karpathy (MIT, see LICENSE.llama2c).
#pragma once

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

typedef struct {
    const float *token_embedding_table; // (vocab_size, dim)
    const float *rms_att_weight;        // (layer, dim)
    const float *rms_ffn_weight;        // (layer, dim)
    const float *wq;                    // (layer, dim, n_heads * head_size)
    const float *wk;                    // (layer, dim, n_kv_heads * head_size)
    const float *wv;                    // (layer, dim, n_kv_heads * head_size)
    const float *wo;                    // (layer, n_heads * head_size, dim)
    const float *w1;                    // (layer, hidden_dim, dim)
    const float *w2;                    // (layer, dim, hidden_dim)
    const float *w3;                    // (layer, hidden_dim, dim)
    const float *rms_final_weight;      // (dim,)
    const float *wcls;
} TransformerWeights;

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
    float *key_cache;   // (layer, seq_len, kv_dim)
    float *value_cache; // (layer, seq_len, kv_dim)
} RunState;

typedef struct {
    Config config; // seq_len is capped to what fits in RAM
    TransformerWeights weights;
    RunState state;
} Transformer;

typedef struct {
    const char *str;
    int id;
} TokenIndex;

typedef struct {
    char **vocab;
    float *vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512];
} Tokenizer;

// checkpoint points to a llama2.c .bin image (Config header + fp32 weights),
// typically memory-mapped from flash. Returns 0 on success.
int build_transformer(Transformer *t, const void *checkpoint, int max_seq_len);
void free_transformer(Transformer *t);
float *forward(Transformer *t, int token, int pos);

// data points to a llama2.c tokenizer .bin image. Returns 0 on success.
int build_tokenizer(Tokenizer *t, const void *data, int vocab_size);
void free_tokenizer(Tokenizer *t);
const char *decode(Tokenizer *t, int prev_token, int token);
// tokens must hold strlen(text) + 3 entries. Returns 0 on success.
int encode(Tokenizer *t, const char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens);

int sample_argmax(const float *probabilities, int n);
