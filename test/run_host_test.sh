#!/usr/bin/env bash
# Builds the inference code for the host and checks, for stories260K with
# greedy sampling:
#  - fp32 weights + fp32 KV cache reproduce llama2.c's output exactly
#    (reference file given as $3), built with -DLLM_EXACT_MATH
#  - q8 weights + int8 KV cache (the firmware's setup) reproduce
#    test/expected_q8_stories260K.txt, which is also what the board prints
# and, given the Spanish model (model.bin and tok.bin of
# huggingface.co/victalejocj/esp32-llm-es-int4; stories260K's sizes don't fit int4 rows):
#  - q4 weights + int8 KV cache reproduce test/expected_q4_esp32-llm-es-int4.txt
# Usage: test/run_host_test.sh <stories260K.bin> <tok512.bin> <llama2c_reference.txt> [<es_model.bin> <es_tok.bin>]
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

build() { # output, extra flags
    /usr/bin/clang -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/main" $2 \
        "$root/test/host_generate.c" "$root/test/parallel_host.c" "$root/main/llama2.c" -lm -o "$1"
}
build "$work/host_generate" ""
# llama2.c's own arithmetic (libm expf, divisions), for the bit-exact comparison with run.c
build "$work/host_generate_exact" "-DLLM_EXACT_MATH"

status=0
check() { # checkpoint tokenizer dtype kv_int8 expected_file prompt [binary]
    python3 "$root/tools/pack_model.py" "$1" "$2" -o "$work/$3.img" --dtype "$3" >/dev/null
    # same steps and context length as the firmware
    "${7:-$work/host_generate}" "$work/$3.img" "$6" 120 256 "$4" > "$work/$3.txt"
    if diff <(tr -d '\n' < "$5") <(tr -d '\n' < "$work/$3.txt") >/dev/null; then
        echo "PASS $3 (kv_int8=$4)"
    else
        echo "FAIL $3 (kv_int8=$4): output differs from $5"
        status=1
    fi
}
check "$1" "$2" f32 0 "$3" "Once upon a time" "$work/host_generate_exact"
check "$1" "$2" q8 1 "$root/test/expected_q8_stories260K.txt" "Once upon a time"
if [ $# -ge 5 ]; then
    check "$4" "$5" q4 1 "$root/test/expected_q4_esp32-llm-es-int4.txt" "Había una vez"
else
    echo "SKIP q4 (pass the Spanish model.bin and tok.bin)"
fi
exit $status
