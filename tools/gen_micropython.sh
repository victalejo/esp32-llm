#!/usr/bin/env bash
# Regenerates components/micropython/micropython_embed (MicroPython's embed
# port, MIT) for components/micropython/mpconfigport.h. Run it again after
# changing that file: the generated qstr table depends on the configuration.
# Usage: tools/gen_micropython.sh [path to a MicroPython checkout at $TAG]
set -euo pipefail
TAG=v1.29.0
root="$(cd "$(dirname "$0")/.." && pwd)"
comp="$root/components/micropython"
if [ $# -ge 1 ]; then
    src="$(cd "$1" && pwd)"
else
    work="$(mktemp -d)"
    trap 'rm -rf "$work"' EXIT
    git clone -q --depth 1 --branch "$TAG" https://github.com/micropython/micropython.git "$work/micropython"
    src="$work/micropython"
fi
[ "$(git -C "$src" describe --tags --exact-match 2>/dev/null)" = "$TAG" ] || { echo "need MicroPython $TAG at $src" >&2; exit 1; }
cd "$comp"
# the host compiler only preprocesses sources to collect qstrs
make -f micropython_embed.mk MICROPYTHON_TOP="$src" CC=/usr/bin/clang -j8 >/dev/null
rm -rf build-embed
cp "$src/LICENSE" micropython_embed/LICENSE
echo "generated $comp/micropython_embed from MicroPython $TAG"
