#!/usr/bin/env bash
# Builds the inference code for the host and checks it reproduces llama2.c's
# greedy output for stories260K.
# Usage: test/run_host_test.sh <stories260K.bin> <tok512.bin> <reference.txt>
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

/usr/bin/clang -std=c11 -O2 -Wall -Wextra -Werror -I"$root/main" \
    "$root/test/host_generate.c" "$root/main/llama2.c" -lm -o "$work/host_generate"
python3 "$root/tools/pack_model.py" "$1" "$2" -o "$work/image.bin" >/dev/null
# 120 steps fit inside the firmware's 128-token context, as on the board
"$work/host_generate" "$work/image.bin" "Once upon a time" 120 128 > "$work/out.txt"

if diff <(tr -d '\n' < "$3") <(tr -d '\n' < "$work/out.txt") >/dev/null; then
    echo "PASS: output matches llama2.c"
else
    echo "FAIL: output differs from llama2.c"
    echo "--- expected"; cat "$3"; echo; echo "--- got"; cat "$work/out.txt"
    exit 1
fi
