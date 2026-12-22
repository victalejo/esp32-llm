#!/usr/bin/env python3
"""Pack a llama2.c checkpoint and tokenizer into an image for the "model" partition.

The layout must match main/model_image.h.
"""
import argparse
import struct
import sys

MAGIC = 0x314D4C4C  # "LLM1"
VERSION = 1
HEADER_SIZE = 64
CONFIG_FORMAT = "<7i"  # dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len


def align(n, a=4):
    return (n + a - 1) // a * a


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", help="llama2.c model .bin (fp32)")
    ap.add_argument("tokenizer", help="llama2.c tokenizer .bin")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--max-size", type=lambda s: int(s, 0), default=0x2F0000,
                    help="size of the model partition (default: %(default)#x)")
    args = ap.parse_args()

    with open(args.checkpoint, "rb") as f:
        checkpoint = f.read()
    with open(args.tokenizer, "rb") as f:
        tokenizer = f.read()

    config = struct.unpack_from(CONFIG_FORMAT, checkpoint)
    names = ("dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "seq_len")
    print(", ".join(f"{k}={v}" for k, v in zip(names, config)))

    checkpoint_offset = HEADER_SIZE
    tokenizer_offset = align(checkpoint_offset + len(checkpoint))
    total = tokenizer_offset + len(tokenizer)
    if total > args.max_size:
        sys.exit(f"image is {total} bytes, partition holds {args.max_size}")

    header = struct.pack("<7I", MAGIC, VERSION, total, checkpoint_offset, len(checkpoint),
                         tokenizer_offset, len(tokenizer))
    header += b"\0" * (HEADER_SIZE - len(header))

    image = bytearray(total)
    image[:HEADER_SIZE] = header
    image[checkpoint_offset:checkpoint_offset + len(checkpoint)] = checkpoint
    image[tokenizer_offset:] = tokenizer
    with open(args.output, "wb") as f:
        f.write(image)
    print(f"wrote {args.output}: {total} bytes ({total / args.max_size:.1%} of partition)")


if __name__ == "__main__":
    main()
