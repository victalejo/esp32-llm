// Inference for Llama-2 style transformers on the ESP32.
// Ported from llama2.c by Andrej Karpathy (MIT, see LICENSE.llama2c).
// Differences from run.c: weights are read in place from a flash mapping,
// int8 weights with per-row scales are supported, the KV cache is capped to
// max_seq_len, and there is no file I/O or exit().

#include "llama2.h"
#include "parallel.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ----------------------------------------------------------------------------
// Transformer

static void free_run_state(RunState *s)
{
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->q);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
    free(s->rope);
    free(s->kbuf);
    free(s->vbuf);
    free(s->xq);
    free(s->xq_scale);
    free(s->xq_sum);
    for (int l = 0; l < s->n_layers; l++) {
        if (s->key_q) {
            free(s->key_q[l]);
            free(s->key_s[l]);
        }
        if (s->value_q) {
            free(s->value_q[l]);
            free(s->value_s[l]);
        }
    }
    free(s->key_q);
    free(s->key_s);
    free(s->value_q);
    free(s->value_s);
    memset(s, 0, sizeof(*s));
}

// int8 cache: one block per layer and tensor, so no single allocation is
// large (the ESP32 heap is fragmented)
static int malloc_kv_int8(RunState *s, const Config *p, int kv_dim)
{
    size_t n = p->n_layers;
    s->key_q = calloc(n, sizeof(int8_t *));
    s->value_q = calloc(n, sizeof(int8_t *));
    s->key_s = calloc(n, sizeof(float *));
    s->value_s = calloc(n, sizeof(float *));
    s->kbuf = calloc(kv_dim, sizeof(float));
    s->vbuf = calloc(kv_dim, sizeof(float));
    if (!s->key_q || !s->value_q || !s->key_s || !s->value_s || !s->kbuf || !s->vbuf) {
        return -1;
    }
    for (size_t l = 0; l < n; l++) {
        s->key_q[l] = calloc((size_t)p->seq_len * kv_dim, 1);
        s->value_q[l] = calloc((size_t)p->seq_len * kv_dim, 1);
        s->key_s[l] = calloc((size_t)p->seq_len * p->n_kv_heads, sizeof(float));
        s->value_s[l] = calloc((size_t)p->seq_len * p->n_kv_heads, sizeof(float));
        if (!s->key_q[l] || !s->value_q[l] || !s->key_s[l] || !s->value_s[l]) {
            return -1;
        }
    }
    return 0;
}

static int malloc_run_state(RunState *s, const Config *p, int kv_int8)
{
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    memset(s, 0, sizeof(*s));
    s->n_layers = p->n_layers;
    s->kv_int8 = kv_int8;
    s->x = calloc(p->dim, sizeof(float));
    s->xb = calloc(p->dim, sizeof(float));
    s->xb2 = calloc(p->dim, sizeof(float));
    s->hb = calloc(p->hidden_dim, sizeof(float));
    s->hb2 = calloc(p->hidden_dim, sizeof(float));
    s->q = calloc(p->dim, sizeof(float));
    int kv_ok;
    if (kv_int8) {
        kv_ok = malloc_kv_int8(s, p, kv_dim) == 0;
    } else {
        s->key_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
        s->value_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
        kv_ok = s->key_cache && s->value_cache;
    }
    s->att = calloc((size_t)p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));
    s->rope = calloc(p->dim / p->n_heads, sizeof(float));
    int max_n = p->dim > p->hidden_dim ? p->dim : p->hidden_dim;
    s->xq = calloc(max_n + 2, sizeof(int16_t)); // the last ldinc reads one pair past the end
    s->xq_scale = calloc(max_n / Q4_GROUP + 1, sizeof(float));
    s->xq_sum = calloc(max_n / Q4_GROUP + 1, sizeof(int32_t));
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q
        || !kv_ok || !s->att || !s->logits || !s->rope || !s->xq || !s->xq_scale || !s->xq_sum) {
        free_run_state(s);
        return -1;
    }
    return 0;
}

static Matrix f32_matrix(const float **ptr, size_t rows, size_t cols)
{
    Matrix m = {.f = *ptr};
    *ptr += rows * cols;
    return m;
}

static void map_f32_weights(TransformerWeights *w, const Config *p, const float *ptr, int shared_weights)
{
    int head_size = p->dim / p->n_heads;
    size_t n_layers = p->n_layers;
    size_t kv_dim = (size_t)p->n_kv_heads * head_size;
    w->token_embedding_table = f32_matrix(&ptr, p->vocab_size, p->dim);
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;
    w->wq = f32_matrix(&ptr, n_layers * p->dim, p->dim);
    w->wk = f32_matrix(&ptr, n_layers * kv_dim, p->dim);
    w->wv = f32_matrix(&ptr, n_layers * kv_dim, p->dim);
    w->wo = f32_matrix(&ptr, n_layers * p->dim, p->dim);
    w->rms_ffn_weight = ptr;
    ptr += n_layers * p->dim;
    w->w1 = f32_matrix(&ptr, n_layers * p->hidden_dim, p->dim);
    w->w2 = f32_matrix(&ptr, n_layers * p->dim, p->hidden_dim);
    w->w3 = f32_matrix(&ptr, n_layers * p->hidden_dim, p->dim);
    w->rms_final_weight = ptr;
    ptr += p->dim;
    ptr += p->seq_len * head_size / 2; // skip legacy freq_cis_real
    ptr += p->seq_len * head_size / 2; // skip legacy freq_cis_imag
    w->wcls = shared_weights ? w->token_embedding_table : (Matrix){.f = ptr};
}

static const uint8_t *align4(const uint8_t *p)
{
    return (const uint8_t *)(((uintptr_t)p + 3) & ~(uintptr_t)3);
}

// layout written by tools/pack_model.py: rows fp32 scales, then rows*cols int8
static Matrix q8_matrix(const uint8_t **ptr, size_t rows, size_t cols)
{
    Matrix m = {.s = (const float *)*ptr};
    *ptr += rows * sizeof(float);
    m.q = (const int8_t *)*ptr;
    *ptr = align4(*ptr + rows * cols);
    return m;
}

// layout written by tools/pack_model.py: rows of Q4_ROW_BYTES(cols), 4-byte aligned when cols % 64 == 0
static Matrix q4_matrix(const uint8_t **ptr, size_t rows, size_t cols)
{
    Matrix m = {.q4 = *ptr};
    *ptr = align4(*ptr + rows * Q4_ROW_BYTES(cols));
    return m;
}

static const float *f32_vector(const uint8_t **ptr, size_t n)
{
    const float *v = (const float *)*ptr;
    *ptr += n * sizeof(float);
    return v;
}

static void map_q8_weights(TransformerWeights *w, const Config *p, const uint8_t *ptr, int shared_weights)
{
    size_t n_layers = p->n_layers;
    size_t kv_dim = (size_t)p->dim * p->n_kv_heads / p->n_heads;
    w->token_embedding_table = q8_matrix(&ptr, p->vocab_size, p->dim);
    w->rms_att_weight = f32_vector(&ptr, n_layers * p->dim);
    w->wq = q8_matrix(&ptr, n_layers * p->dim, p->dim);
    w->wk = q8_matrix(&ptr, n_layers * kv_dim, p->dim);
    w->wv = q8_matrix(&ptr, n_layers * kv_dim, p->dim);
    w->wo = q8_matrix(&ptr, n_layers * p->dim, p->dim);
    w->rms_ffn_weight = f32_vector(&ptr, n_layers * p->dim);
    w->w1 = q8_matrix(&ptr, n_layers * p->hidden_dim, p->dim);
    w->w2 = q8_matrix(&ptr, n_layers * p->dim, p->hidden_dim);
    w->w3 = q8_matrix(&ptr, n_layers * p->hidden_dim, p->dim);
    w->rms_final_weight = f32_vector(&ptr, p->dim);
    w->wcls = shared_weights ? w->token_embedding_table : q8_matrix(&ptr, p->vocab_size, p->dim);
}

static void map_q4_weights(TransformerWeights *w, const Config *p, const uint8_t *ptr, int shared_weights)
{
    size_t n_layers = p->n_layers;
    size_t kv_dim = (size_t)p->dim * p->n_kv_heads / p->n_heads;
    w->token_embedding_table = q4_matrix(&ptr, p->vocab_size, p->dim);
    w->rms_att_weight = f32_vector(&ptr, n_layers * p->dim);
    w->wq = q4_matrix(&ptr, n_layers * p->dim, p->dim);
    w->wk = q4_matrix(&ptr, n_layers * kv_dim, p->dim);
    w->wv = q4_matrix(&ptr, n_layers * kv_dim, p->dim);
    w->wo = q4_matrix(&ptr, n_layers * p->dim, p->dim);
    w->rms_ffn_weight = f32_vector(&ptr, n_layers * p->dim);
    w->w1 = q4_matrix(&ptr, n_layers * p->hidden_dim, p->dim);
    w->w2 = q4_matrix(&ptr, n_layers * p->dim, p->hidden_dim);
    w->w3 = q4_matrix(&ptr, n_layers * p->hidden_dim, p->dim);
    w->rms_final_weight = f32_vector(&ptr, p->dim);
    w->wcls = shared_weights ? w->token_embedding_table : q4_matrix(&ptr, p->vocab_size, p->dim);
}

int build_transformer(Transformer *t, const void *checkpoint, CheckpointFormat format, int max_seq_len,
                      int kv_int8)
{
    memcpy(&t->config, checkpoint, sizeof(Config));
    if (format == CHECKPOINT_F32) {
        // a negative vocab size is the legacy signal for unshared classifier weights
        int shared_weights = t->config.vocab_size > 0 ? 1 : 0;
        t->config.vocab_size = abs(t->config.vocab_size);
        const float *weights = (const float *)checkpoint + sizeof(Config) / sizeof(float);
        // the checkpoint's seq_len determines the layout, so map before capping it
        map_f32_weights(&t->weights, &t->config, weights, shared_weights);
    } else if (format == CHECKPOINT_Q8 || format == CHECKPOINT_Q4) {
        int32_t shared_weights;
        memcpy(&shared_weights, (const uint8_t *)checkpoint + sizeof(Config), sizeof(shared_weights));
        const uint8_t *ptr = (const uint8_t *)checkpoint + sizeof(Config) + sizeof(shared_weights);
        if (format == CHECKPOINT_Q8) {
            map_q8_weights(&t->weights, &t->config, ptr, shared_weights);
        } else if (t->config.dim % 64 == 0 && t->config.hidden_dim % 64 == 0) {
            map_q4_weights(&t->weights, &t->config, ptr, shared_weights);
        } else {
            return -1; // q4 rows are only 4-byte aligned for multiples of 64 columns
        }
    } else {
        return -1;
    }
    if (max_seq_len > 0 && t->config.seq_len > max_seq_len) {
        t->config.seq_len = max_seq_len;
    }
    return malloc_run_state(&t->state, &t->config, kv_int8);
}

void free_transformer(Transformer *t)
{
    free_run_state(&t->state);
}

static void rmsnorm(float *o, const float *x, const float *weight, int size)
{
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

#ifdef LLM_EXACT_MATH
// llama2.c's arithmetic (libm expf, divisions), to check the port against run.c
#define EXPF expf
#define RECIP_MUL(x, d) ((x) / (d))
#else
// exp(x) = 2^n * 2^f with x * log2(e) = n + f, |f| <= 0.5; 2^f by its Taylor
// series to degree 6 (relative error ~1e-7). libm's expf is a slow call on the
// ESP32 and this runs ~5700 times per token (softmax and SiLU).
static inline __attribute__((always_inline)) float fast_expf(float x)
{
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    float t = x * 1.44269504f;
    int32_t n = (int32_t)(t >= 0.0f ? t + 0.5f : t - 0.5f);
    float f = t - (float)n;
    float p = 1.0f + f * (0.693147181f + f * (0.240226507f + f * (0.0555041087f + f * (0.00961812911f
            + f * (0.00133335581f + f * 0.000154035304f)))));
    uint32_t bits;
    memcpy(&bits, &p, sizeof(bits));
    bits += (uint32_t)n << 23;
    memcpy(&p, &bits, sizeof(p));
    return p;
}
#define EXPF fast_expf
// division is a library call on the ESP32: multiply by the reciprocal instead
#define RECIP_MUL(x, d) ((x) * (1.0f / (d)))

// sin and cos of x >= 0 without libm, whose last bits differ between newlib and
// the host's libm (and test/run_host_test.sh wants identical bits): reduce by
// pi/2 (split in two constants), then Taylor to degree 7 / 8 on [-pi/4, pi/4].
static void fast_sincos(float x, float *sin_out, float *cos_out)
{
    int32_t q = (int32_t)(x * 0.636619772f + 0.5f); // nearest multiple of pi/2
    float r = (x - (float)q * 1.5703125f) - (float)q * 4.83826794897e-4f;
    float r2 = r * r;
    float sr = r * (1.0f + r2 * (-1.66666667e-1f + r2 * (8.33333333e-3f + r2 * -1.98412698e-4f)));
    float cr = 1.0f + r2 * (-0.5f + r2 * (4.16666667e-2f + r2 * (-1.38888889e-3f + r2 * 2.48015873e-5f)));
    switch (q & 3) {
    case 0: *sin_out = sr; *cos_out = cr; break;
    case 1: *sin_out = cr; *cos_out = -sr; break;
    case 2: *sin_out = -sr; *cos_out = -cr; break;
    default: *sin_out = -cr; *cos_out = sr; break;
    }
}
#endif

static void softmax(float *x, int size)
{
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = EXPF(x[i] - max_val);
        sum += x[i];
    }
#ifdef LLM_EXACT_MATH
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
#else
    float inv = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        x[i] *= inv;
    }
#endif
}

// rows [row, ...) of a matrix stack with cols columns
static Matrix matrix_rows(Matrix m, size_t row, size_t cols)
{
    if (m.q4) {
        m.q4 += row * Q4_ROW_BYTES(cols);
    } else if (m.q) {
        m.q += row * cols;
        m.s += row;
    } else {
        m.f += row * cols;
    }
    return m;
}

// IEEE half to float for the scales, which tools/pack_model.py keeps positive and
// normal (>= 2^-14): rebias the exponent from 15 to 127
static inline __attribute__((always_inline)) float fp16_to_f32(uint16_t h)
{
    uint32_t bits = ((uint32_t)h << 13) + ((uint32_t)(127 - 15) << 23);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

typedef struct {
    float *xout;
    const float *x;
    Matrix w;
    int n;
    const RunState *s; // int8 copy of x for int4 weights
} MatmulJob;

// Dot product of one group: Q4_GROUP int4 weights (4 words, stored + 8) and x as
// pairs. Masking a weight word with 0x000F000F after shifting it by 4*s leaves
// weights s and s + 4 in its two 16-bit halves, so quantize_input() stores x in
// the same order: x[s], x[s + 4] for s = 0..3 in every block of 8.
#if defined(__XTENSA__)
// MAC16: each mula multiplies-accumulates one 16-bit half and the .ldinc forms
// load the next x pair in the same instruction. The interrupt handlers save
// ACC and M0-M3 (xthal_save_extra_nw).
#define Q4_WORD(off)                                         \
    "l32i %[b], %[w], " #off "\n"                             \
    "and %[p], %[b], %[mask]\n"                               \
    "mula.da.ll.ldinc m1, %[xp], m0, %[p]\n"                  \
    "mula.da.hh m0, %[p]\n"                                   \
    "srli %[t], %[b], 4\n"                                    \
    "and %[p], %[t], %[mask]\n"                               \
    "mula.da.ll.ldinc m0, %[xp], m1, %[p]\n"                  \
    "mula.da.hh m1, %[p]\n"                                   \
    "srli %[t], %[b], 8\n"                                    \
    "and %[p], %[t], %[mask]\n"                               \
    "mula.da.ll.ldinc m1, %[xp], m0, %[p]\n"                  \
    "mula.da.hh m0, %[p]\n"                                   \
    "srli %[t], %[b], 12\n"                                   \
    "and %[p], %[t], %[mask]\n"                               \
    "mula.da.ll.ldinc m0, %[xp], m1, %[p]\n"                  \
    "mula.da.hh m1, %[p]\n"

static inline __attribute__((always_inline)) int32_t dot_q4_group(const uint32_t *w, const int16_t *x)
{
    int32_t acc;
    uint32_t b, p, t;
    const int16_t *xp = x - 2; // ldinc increments before loading
    __asm__ volatile("ldinc m0, %[xp]\n"
                     // first pair with mul instead of mula: resets ACC without a wsr
                     "l32i %[b], %[w], 0\n"
                     "and %[p], %[b], %[mask]\n"
                     "mul.da.ll m0, %[p]\n"
                     "ldinc m1, %[xp]\n"
                     "mula.da.hh m0, %[p]\n"
                     "srli %[t], %[b], 4\n"
                     "and %[p], %[t], %[mask]\n"
                     "mula.da.ll.ldinc m0, %[xp], m1, %[p]\n"
                     "mula.da.hh m1, %[p]\n"
                     "srli %[t], %[b], 8\n"
                     "and %[p], %[t], %[mask]\n"
                     "mula.da.ll.ldinc m1, %[xp], m0, %[p]\n"
                     "mula.da.hh m0, %[p]\n"
                     "srli %[t], %[b], 12\n"
                     "and %[p], %[t], %[mask]\n"
                     "mula.da.ll.ldinc m0, %[xp], m1, %[p]\n"
                     "mula.da.hh m1, %[p]\n"
                     Q4_WORD(4) Q4_WORD(8) Q4_WORD(12)
                     "rsr.acclo %[acc]\n"
                     : [acc] "=a"(acc), [b] "=&a"(b), [p] "=&a"(p), [t] "=&a"(t), [xp] "+a"(xp)
                     : [w] "a"(w), [mask] "a"(0x000F000Fu)
                     : "memory");
    return acc;
}
#else
static inline int32_t dot_q4_group(const uint32_t *w, const int16_t *x)
{
    int32_t acc = 0;
    for (int k = 0; k < Q4_GROUP / 8; k++, x += 8) {
        for (int s = 0; s < 4; s++) {
            uint32_t p = (w[k] >> (4 * s)) & 0x000F000Fu;
            acc += (int32_t)(p & 0xffff) * x[2 * s] + (int32_t)(p >> 16) * x[2 * s + 1];
        }
    }
    return acc;
}
#endif

// int4 rows times int8 x: integer products within a group, one float multiply per group
static void matmul_rows_q4(const MatmulJob *job, int start, int end)
{
    int n = job->n;
    int groups = n / Q4_GROUP;
    const int16_t *xq = job->s->xq;
    const float *xs = job->s->xq_scale;
    const int32_t *xsum = job->s->xq_sum;
    for (int i = start; i < end; i++) {
        const uint8_t *row = job->w.q4 + (size_t)i * Q4_ROW_BYTES(n);
        const uint16_t *scales = (const uint16_t *)row;
        const uint32_t *packed = (const uint32_t *)(row + groups * 2);
        float val = 0.0f;
        for (int g = 0; g < groups; g++, packed += Q4_GROUP / 8) {
            int32_t acc = dot_q4_group(packed, xq + g * Q4_GROUP);
            acc -= 8 * xsum[g]; // undo the +8 offset of every weight at once
            val += (float)acc * fp16_to_f32(scales[g]) * xs[g];
        }
        job->xout[i] = val;
    }
}

static void matmul_rows(void *ctx, int start, int end)
{
    const MatmulJob *job = ctx;
    const float *x = job->x;
    int n = job->n;
    if (job->w.q4) {
        matmul_rows_q4(job, start, end);
        return;
    }
    if (job->w.q) {
        for (int i = start; i < end; i++) {
            const int8_t *row = job->w.q + (size_t)i * n;
            float val = 0.0f;
            for (int j = 0; j < n; j++) {
                val += row[j] * x[j];
            }
            job->xout[i] = val * job->w.s[i];
        }
        return;
    }
    for (int i = start; i < end; i++) {
        const float *row = job->w.f + (size_t)i * n;
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += row[j] * x[j];
        }
        job->xout[i] = val;
    }
}

// symmetric int8 per group of Q4_GROUP, plus each group's sum for the int4 offset
static void quantize_input(RunState *s, const float *x, int n)
{
    for (int g = 0; g < n / Q4_GROUP; g++) {
        const float *xg = x + g * Q4_GROUP;
        // plain compares and one division: fmaxf() and divisions are library calls on the ESP32
        float m = 0.0f;
        for (int i = 0; i < Q4_GROUP; i++) {
            float a = fabsf(xg[i]);
            m = a > m ? a : m;
        }
        float scale = m * (1.0f / 127.0f);
        float inv = m > 0.0f ? 127.0f / m : 0.0f;
        int32_t sum = 0;
        for (int i = 0; i < Q4_GROUP; i++) {
            // round half away from zero; roundf() is a slow library call on the ESP32
            float v = xg[i] * inv;
            int8_t q = (int8_t)(v >= 0.0f ? (int32_t)(v + 0.5f) : -(int32_t)(0.5f - v));
            // pair order of dot_q4_group(): within each 8, x[s] and x[s + 4] side by side
            int k = i % 8;
            s->xq[g * Q4_GROUP + i / 8 * 8 + (k < 4 ? 2 * k : 2 * (k - 4) + 1)] = q;
            sum += q;
        }
        s->xq_scale[g] = scale;
        s->xq_sum[g] = sum;
    }
}

// W (d,n) @ x (n,) -> xout (d,), rows split across cores
static void matmul(RunState *s, float *xout, const float *x, Matrix w, int n, int d)
{
    if (w.q4) {
        quantize_input(s, x, n);
    }
    MatmulJob job = {.xout = xout, .x = x, .w = w, .n = n, .s = s};
    parallel_for(matmul_rows, &job, d);
}

// symmetric int8 with one scale per head
static void quantize_heads(int8_t *q, float *scales, const float *x, int n_heads, int head_size)
{
    for (int h = 0; h < n_heads; h++) {
        const float *xh = x + h * head_size;
        float m = 0.0f;
        for (int i = 0; i < head_size; i++) {
            m = fmaxf(m, fabsf(xh[i]));
        }
        float scale = m / 127.0f;
        float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (int i = 0; i < head_size; i++) {
            q[h * head_size + i] = (int8_t)lrintf(xh[i] * inv);
        }
        scales[h] = scale;
    }
}

typedef struct {
    const Config *p;
    RunState *s;
    int layer;
    int pos;
} AttentionJob;

static void attention_heads(void *ctx, int start, int end)
{
    const AttentionJob *job = ctx;
    const Config *p = job->p;
    RunState *s = job->s;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int head_size = p->dim / p->n_heads;
    int l = job->layer;
    int loff = l * p->seq_len * kv_dim;
    int pos = job->pos;
    float sqrt_head_size = sqrtf(head_size); // once, not per position
    for (int h = start; h < end; h++) {
        const float *q = s->q + h * head_size;
        float *att = s->att + h * p->seq_len;
        int kvh = h / kv_mul;
        for (int t = 0; t <= pos; t++) {
            float score = 0.0f;
            if (s->kv_int8) {
                const int8_t *k = s->key_q[l] + t * kv_dim + kvh * head_size;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                score *= s->key_s[l][t * p->n_kv_heads + kvh];
            } else {
                const float *k = s->key_cache + loff + t * kv_dim + kvh * head_size;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
            }
            att[t] = RECIP_MUL(score, sqrt_head_size);
        }
        softmax(att, pos + 1);

        float *xb = s->xb + h * head_size;
        memset(xb, 0, head_size * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            float a = att[t];
            if (s->kv_int8) {
                const int8_t *v = s->value_q[l] + t * kv_dim + kvh * head_size;
                a *= s->value_s[l][t * p->n_kv_heads + kvh];
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            } else {
                const float *v = s->value_cache + loff + t * kv_dim + kvh * head_size;
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }
    }
}

float *forward(Transformer *transformer, int token, int pos)
{
    const Config *p = &transformer->config;
    const TransformerWeights *w = &transformer->weights;
    RunState *s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;

    Matrix emb = matrix_rows(w->token_embedding_table, token, dim);
    if (emb.q4) {
        const uint16_t *scales = (const uint16_t *)emb.q4;
        const uint8_t *packed = emb.q4 + dim / Q4_GROUP * 2;
        for (int i = 0; i < dim; i++) {
            int q = (i & 1 ? packed[i / 2] >> 4 : packed[i / 2] & 15) - 8;
            x[i] = q * fp16_to_f32(scales[i / Q4_GROUP]);
        }
    } else if (emb.q) {
        for (int i = 0; i < dim; i++) {
            x[i] = emb.q[i] * emb.s[0];
        }
    } else {
        memcpy(x, emb.f, dim * sizeof(*x));
    }

    // the RoPE rotation depends only on pos and the position within the head,
    // so compute it once per token instead of once per layer and head
    for (int head_dim = 0; head_dim < head_size; head_dim += 2) {
#ifdef LLM_EXACT_MATH
        float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
        float val = pos * freq;
        s->rope[head_dim] = cosf(val);
        s->rope[head_dim + 1] = sinf(val);
#else
        // 10000^(-head_dim / head_size) = exp(-ln(10000) * head_dim / head_size)
        float freq = fast_expf(-9.21034037f * head_dim * (1.0f / head_size));
        fast_sincos(pos * freq, &s->rope[head_dim + 1], &s->rope[head_dim]);
#endif
    }

    for (int l = 0; l < p->n_layers; l++) {
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);

        if (s->kv_int8) {
            s->k = s->kbuf;
            s->v = s->vbuf;
        } else {
            int loff = l * p->seq_len * kv_dim;
            s->k = s->key_cache + loff + pos * kv_dim;
            s->v = s->value_cache + loff + pos * kv_dim;
        }

        matmul(s, s->q, s->xb, matrix_rows(w->wq, (size_t)l * dim, dim), dim, dim);
        matmul(s, s->k, s->xb, matrix_rows(w->wk, (size_t)l * kv_dim, dim), dim, kv_dim);
        matmul(s, s->v, s->xb, matrix_rows(w->wv, (size_t)l * kv_dim, dim), dim, kv_dim);

        // RoPE: rotate q and k in each head
        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float fcr = s->rope[head_dim];
            float fci = s->rope[head_dim + 1];
            int rotn = i < kv_dim ? 2 : 1;
            for (int v = 0; v < rotn; v++) {
                float *vec = v == 0 ? s->q : s->k;
                float v0 = vec[i];
                float v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        if (s->kv_int8) {
            int n_kv = p->n_kv_heads;
            quantize_heads(s->key_q[l] + pos * kv_dim, s->key_s[l] + pos * n_kv, s->k, n_kv, head_size);
            quantize_heads(s->value_q[l] + pos * kv_dim, s->value_s[l] + pos * n_kv, s->v, n_kv, head_size);
        }

        AttentionJob att_job = {.p = p, .s = s, .layer = l, .pos = pos};
        parallel_for(attention_heads, &att_job, p->n_heads);

        matmul(s, s->xb2, s->xb, matrix_rows(w->wo, (size_t)l * dim, dim), dim, dim);
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb2[i];
        }

        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);

        // FFN: w2(silu(w1(x)) * w3(x))
        matmul(s, s->hb, s->xb, matrix_rows(w->w1, (size_t)l * hidden_dim, dim), dim, hidden_dim);
        matmul(s, s->hb2, s->xb, matrix_rows(w->w3, (size_t)l * hidden_dim, dim), dim, hidden_dim);
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + EXPF(-val)));
            val *= s->hb2[i];
            s->hb[i] = val;
        }
        matmul(s, s->xb, s->hb, matrix_rows(w->w2, (size_t)l * dim, hidden_dim), hidden_dim, dim);
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb[i];
        }
    }

    rmsnorm(x, x, w->rms_final_weight, dim);
    matmul(s, s->logits, x, w->wcls, p->dim, p->vocab_size);
    return s->logits;
}

// ----------------------------------------------------------------------------
// BPE tokenizer

static int compare_tokens(const void *a, const void *b)
{
    return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}

int build_tokenizer(Tokenizer *t, const void *data, int vocab_size)
{
    const uint8_t *p = data;
    memset(t, 0, sizeof(*t));
    t->vocab_size = vocab_size;
    t->vocab = calloc(vocab_size, sizeof(char *));
    t->vocab_scores = malloc(vocab_size * sizeof(float));
    if (!t->vocab || !t->vocab_scores) {
        free_tokenizer(t);
        return -1;
    }
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    // the source may be unaligned flash memory, so copy every field
    memcpy(&t->max_token_length, p, sizeof(int));
    p += sizeof(int);
    for (int i = 0; i < vocab_size; i++) {
        int len;
        memcpy(t->vocab_scores + i, p, sizeof(float));
        p += sizeof(float);
        memcpy(&len, p, sizeof(int));
        p += sizeof(int);
        t->vocab[i] = malloc(len + 1);
        if (!t->vocab[i]) {
            free_tokenizer(t);
            return -1;
        }
        memcpy(t->vocab[i], p, len);
        t->vocab[i][len] = '\0';
        p += len;
    }
    return 0;
}

void free_tokenizer(Tokenizer *t)
{
    if (t->vocab) {
        for (int i = 0; i < t->vocab_size; i++) {
            free(t->vocab[i]);
        }
    }
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
    memset(t, 0, sizeof(*t));
}

const char *decode(Tokenizer *t, int prev_token, int token)
{
    const char *piece = t->vocab[token];
    // following BOS, sentencepiece strips the leading whitespace
    if (prev_token == 1 && piece[0] == ' ') {
        piece++;
    }
    // raw byte tokens look like '<0x01>'
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (const char *)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

static int str_lookup(const char *str, const TokenIndex *sorted_vocab, int vocab_size)
{
    TokenIndex tok = {.str = str};
    const TokenIndex *res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

int encode(Tokenizer *t, const char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens)
{
    if (text == NULL) {
        return -1;
    }
    if (t->sorted_vocab == NULL) {
        t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
        if (!t->sorted_vocab) {
            return -1;
        }
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    // *2 for concat, +1 for null terminator, +2 for UTF-8 when max_token_length is 1
    char *str_buffer = malloc(t->max_token_length * 2 + 1 + 2);
    if (!str_buffer) {
        return -1;
    }
    size_t str_len = 0;
    *n_tokens = 0;

    if (bos) {
        tokens[(*n_tokens)++] = 1;
    }
    // add_dummy_prefix is true by default
    if (text[0] != '\0') {
        tokens[(*n_tokens)++] = str_lookup(" ", t->sorted_vocab, t->vocab_size);
    }

    for (const char *c = text; *c != '\0'; c++) {
        // reset the buffer unless this is a UTF-8 continuation byte
        if ((*c & 0xC0) != 0x80) {
            str_len = 0;
        }
        str_buffer[str_len++] = *c;
        str_buffer[str_len] = '\0';
        if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            tokens[(*n_tokens)++] = id;
        } else {
            // byte fallback: the first 3 vocab entries are <unk>, <s>, </s>
            for (size_t i = 0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0;
    }

    // merge the best scoring consecutive pair until no merge is possible
    while (1) {
        float best_score = -1e10f;
        int best_id = -1;
        int best_idx = -1;
        for (int i = 0; i < (*n_tokens - 1); i++) {
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }
        if (best_idx == -1) {
            break;
        }
        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < (*n_tokens - 1); i++) {
            tokens[i] = tokens[i + 1];
        }
        (*n_tokens)--;
    }

    if (eos) {
        tokens[(*n_tokens)++] = 2;
    }
    free(str_buffer);
    return 0;
}

// ----------------------------------------------------------------------------
// Sampling

int sample_argmax(const float *probabilities, int n)
{
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}
