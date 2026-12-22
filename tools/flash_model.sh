#!/usr/bin/env bash
# Pack a llama2.c checkpoint + tokenizer and write it to the "model" partition.
# Usage: tools/flash_model.sh <checkpoint.bin> <tokenizer.bin> [port]
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "usage: $0 <checkpoint.bin> <tokenizer.bin> [port]" >&2
    exit 1
fi

here="$(cd "$(dirname "$0")" && pwd)"
port="${3:-${ESPPORT:-/dev/cu.usbserial-0001}}"
# 115200 is the safe default: this board's USB-serial link drops bytes at 460800
baud="${ESPBAUD:-115200}"
workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT
image="$workdir/model_image.bin"

python3 "$here/pack_model.py" "$1" "$2" -o "$image" --dtype "${DTYPE:-q8}"
# offset of the "model" partition in partitions.csv
esptool --port "$port" --baud "$baud" write-flash 0x110000 "$image"
