#!/usr/bin/env bash
# Builds the inference code for the host and checks, for stories260K with
# greedy sampling:
#  - fp32 reproduces llama2.c's output exactly (reference file given as $3)
#  - q8 reproduces test/expected_q8_stories260K.txt (also what the board prints)
# Usage: test/run_host_test.sh <stories260K.bin> <tok512.bin> <llama2c_reference.txt>
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

/usr/bin/clang -std=c11 -O2 -Wall -Wextra -Werror -I"$root/main" \
    "$root/test/host_generate.c" "$root/test/parallel_host.c" "$root/main/llama2.c" -lm -o "$work/host_generate"

status=0
check() { # dtype expected_file
    python3 "$root/tools/pack_model.py" "$1" "$2" -o "$work/$3.img" --dtype "$3" >/dev/null
    # 120 steps fit inside the firmware's 128-token context, as on the board
    "$work/host_generate" "$work/$3.img" "Once upon a time" 120 128 > "$work/$3.txt"
    if diff <(tr -d '\n' < "$4") <(tr -d '\n' < "$work/$3.txt") >/dev/null; then
        echo "PASS $3"
    else
        echo "FAIL $3: output differs from $4"
        status=1
    fi
}
check "$1" "$2" f32 "$3"
check "$1" "$2" q8 "$root/test/expected_q8_stories260K.txt"
exit $status
