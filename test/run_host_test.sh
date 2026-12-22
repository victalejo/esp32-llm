#!/usr/bin/env bash
# Builds the inference code for the host and checks, for stories260K with
# greedy sampling:
#  - fp32 weights + fp32 KV cache reproduce llama2.c's output exactly
#    (reference file given as $3)
#  - q8 weights + int8 KV cache (the firmware's setup) reproduce
#    test/expected_q8_stories260K.txt, which is also what the board prints
# Usage: test/run_host_test.sh <stories260K.bin> <tok512.bin> <llama2c_reference.txt>
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

/usr/bin/clang -std=c11 -O2 -Wall -Wextra -Werror -I"$root/main" \
    "$root/test/host_generate.c" "$root/test/parallel_host.c" "$root/main/llama2.c" -lm -o "$work/host_generate"

status=0
check() { # checkpoint tokenizer dtype kv_int8 expected_file
    python3 "$root/tools/pack_model.py" "$1" "$2" -o "$work/$3.img" --dtype "$3" >/dev/null
    # same prompt, steps and context length as the firmware
    "$work/host_generate" "$work/$3.img" "Once upon a time" 120 256 "$4" > "$work/$3.txt"
    if diff <(tr -d '\n' < "$5") <(tr -d '\n' < "$work/$3.txt") >/dev/null; then
        echo "PASS $3 (kv_int8=$4)"
    else
        echo "FAIL $3 (kv_int8=$4): output differs from $5"
        status=1
    fi
}
check "$1" "$2" f32 0 "$3"
check "$1" "$2" q8 1 "$root/test/expected_q8_stories260K.txt"
exit $status
