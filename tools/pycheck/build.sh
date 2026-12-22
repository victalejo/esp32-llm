#!/usr/bin/env bash
# Builds tools/pycheck/build/pycheck from the same MicroPython and pyrun_core.c
# as the firmware. Extra arguments go to the compiler, e.g. -DSTACK_LIMIT=8000.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
comp="$here/../../components/micropython"
mkdir -p "$here/build"
# /usr/bin/clang: plain `cc` may be aliased in interactive shells; CC=gcc on Linux.
# MICROPY_GCREGS_SETJMP: the GC finds pointers held in registers through
# setjmp(), MicroPython's portable fallback, rather than its aarch64 asm.
"${CC:-/usr/bin/clang}" -std=gnu99 -O2 -DNDEBUG -DMICROPY_GCREGS_SETJMP=1 -Wall -Werror "$@" \
    -I"$comp" -I"$comp/include" -I"$comp/micropython_embed" \
    "$comp"/micropython_embed/py/*.c "$comp/micropython_embed/shared/runtime/gchelper_generic.c" \
    "$comp/pyrun_core.c" "$here/pycheck.c" -o "$here/build/pycheck" -lm  # libm: separate on Linux
