// Host build of the firmware's inference path, for checking it against llama2.c.
// Usage: host_generate <model_image.bin> <prompt> <steps> <max_seq_len> <kv_int8>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llama2.h"
#include "model_image.h"

static void print_piece(const char *piece)
{
    if (piece == NULL || piece[0] == '\0') {
        return;
    }
    if (piece[1] == '\0' && !(isprint((unsigned char)piece[0]) || isspace((unsigned char)piece[0]))) {
        return;
    }
    fputs(piece, stdout);
}

int main(int argc, char **argv)
{
    if (argc != 6) {
        fprintf(stderr, "usage: %s <model_image.bin> <prompt> <steps> <max_seq_len> <kv_int8>\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *image = malloc(size);
    if (!image || fread(image, 1, size, f) != (size_t)size) {
        fprintf(stderr, "cannot read image\n");
        return 1;
    }
    fclose(f);

    const model_image_header_t *h = (const model_image_header_t *)image;
    if (h->magic != MODEL_IMAGE_MAGIC || h->version != MODEL_IMAGE_VERSION || h->total_size != (uint32_t)size) {
        fprintf(stderr, "bad image header\n");
        return 1;
    }
    Transformer t;
    Tokenizer tok;
    if (build_transformer(&t, image + h->checkpoint_offset, h->checkpoint_format, atoi(argv[4]), atoi(argv[5])) != 0
        || build_tokenizer(&tok, image + h->tokenizer_offset, t.config.vocab_size) != 0) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    const char *prompt = argv[2];
    int steps = atoi(argv[3]);
    if (steps > t.config.seq_len) {
        steps = t.config.seq_len;
    }
    int *prompt_tokens = malloc((strlen(prompt) + 3) * sizeof(int));
    int n = 0;
    if (encode(&tok, prompt, 1, 0, prompt_tokens, &n) != 0 || n < 1) {
        fprintf(stderr, "cannot encode prompt\n");
        return 1;
    }
    int token = prompt_tokens[0];
    for (int pos = 0; pos < steps;) {
        float *logits = forward(&t, token, pos);
        int next = pos < n - 1 ? prompt_tokens[pos + 1] : sample_argmax(logits, t.config.vocab_size);
        pos++;
        if (next == 1) {
            break;
        }
        print_piece(decode(&tok, token, next));
        token = next;
    }
    printf("\n");
    free(prompt_tokens);
    free_tokenizer(&tok);
    free_transformer(&t);
    free(image);
    return 0;
}
