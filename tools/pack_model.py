#!/usr/bin/env python3
"""Pack a llama2.c checkpoint and tokenizer into an image for the "model" partition.

With --dtype q8 (the default) the fp32 weights are converted to int8 with one
fp32 scale per matrix row; norms stay fp32. With --dtype q4 they become int4
in [-7, 7] with one fp16 scale per group of 32 weights (for models trained
with tools/train/llm_es.py --qat-group 32). The layout must match
main/model_image.h and map_q8_weights() / map_q4_weights() in main/llama2.c.

The tokenizer is rewritten so the firmware uses it in place from flash, with no
copy in RAM (see build_tokenizer() in main/llama2.c): max_token_length, the
scores, one offset per piece, the piece ids sorted by their bytes (for binary
search in encode()), then the NUL-terminated pieces.
"""
import argparse
import struct
import sys
from array import array

MAGIC = 0x314D4C4C  # "LLM1"
VERSION = 2  # 2: tokenizer in the layout above
HEADER_SIZE = 64
FORMAT_F32 = 0
FORMAT_Q8 = 1
FORMAT_Q4 = 2
Q4_GROUP = 32  # Q4_GROUP in main/llama2.h
CONFIG_FORMAT = "<7i"  # dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len
CONFIG_NAMES = ("dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "seq_len")


def align(n, a=4):
    return (n + a - 1) // a * a


def read_f32_checkpoint(data):
    """Split a llama2.c fp32 checkpoint into its tensors (same order as run.c)."""
    cfg = dict(zip(CONFIG_NAMES, struct.unpack_from(CONFIG_FORMAT, data)))
    shared = cfg["vocab_size"] > 0
    cfg["vocab_size"] = abs(cfg["vocab_size"])
    weights = array("f")
    weights.frombytes(data[struct.calcsize(CONFIG_FORMAT):])
    if sys.byteorder != "little":
        weights.byteswap()

    dim, hidden, layers = cfg["dim"], cfg["hidden_dim"], cfg["n_layers"]
    head_size = dim // cfg["n_heads"]
    kv_dim = cfg["n_kv_heads"] * head_size
    vocab = cfg["vocab_size"]
    pos = 0

    def take(n):
        nonlocal pos
        t = weights[pos:pos + n]
        pos += n
        return t

    # (name, tensor, rows, cols); cols is None for vectors kept in fp32
    tensors = [
        ("token_embedding", take(vocab * dim), vocab, dim),
        ("rms_att", take(layers * dim), None, None),
        ("wq", take(layers * dim * dim), layers * dim, dim),
        ("wk", take(layers * kv_dim * dim), layers * kv_dim, dim),
        ("wv", take(layers * kv_dim * dim), layers * kv_dim, dim),
        ("wo", take(layers * dim * dim), layers * dim, dim),
        ("rms_ffn", take(layers * dim), None, None),
        ("w1", take(layers * hidden * dim), layers * hidden, dim),
        ("w2", take(layers * dim * hidden), layers * dim, hidden),
        ("w3", take(layers * hidden * dim), layers * hidden, dim),
        ("rms_final", take(dim), None, None),
    ]
    take(cfg["seq_len"] * head_size)  # legacy freq_cis_real + freq_cis_imag
    if not shared:
        tensors.append(("wcls", take(vocab * dim), vocab, dim))
    if pos > len(weights):
        sys.exit("checkpoint is truncated")
    return cfg, shared, tensors


def quantize_rows(t, rows, cols):
    """Symmetric int8 quantization with one scale per row. Returns (scales, q, max_err)."""
    scales = array("f")
    q = array("b")
    max_err = 0.0
    for r in range(rows):
        row = t[r * cols:(r + 1) * cols]
        m = max(abs(v) for v in row)
        scale = m / 127.0 if m > 0 else 1.0
        scales.append(scale)
        for v in row:
            qv = max(-127, min(127, round(v / scale)))
            q.append(qv)
            max_err = max(max_err, abs(qv * scale - v))
    return scales, q, max_err


def fp16(v):
    """v rounded to the nearest IEEE half, and its bits."""
    bits = struct.pack("<e", v)
    return struct.unpack("<e", bits)[0], bits


def quantize_q4_rows(t, rows, cols):
    """Rows of fp16 group scales then weights + 8 packed two per byte, low nibble first.

    Same rounding as fake_int4() in tools/train/llm_es.py. Returns (bytes, max_err)."""
    out = bytearray()
    max_err = 0.0
    for r in range(rows):
        row = t[r * cols:(r + 1) * cols]
        q = []
        for g in range(0, cols, Q4_GROUP):
            group = row[g:g + Q4_GROUP]
            # at least the smallest normal half: the firmware's fp16_to_f32() skips subnormals
            scale, bits = fp16(max(max(abs(v) for v in group) / 7, 2.0 ** -14))
            out += bits
            for v in group:
                qv = max(-7, min(7, round(v / scale)))
                q.append(qv)
                max_err = max(max_err, abs(qv * scale - v))
        out += bytes((q[i] + 8) | ((q[i + 1] + 8) << 4) for i in range(0, cols, 2))
    return out, max_err


def build_q4_checkpoint(cfg, shared, tensors):
    if cfg["dim"] % 64 or cfg["hidden_dim"] % 64:
        sys.exit("q4 needs dim and hidden_dim to be multiples of 64 (aligned rows)")
    out = bytearray(struct.pack(CONFIG_FORMAT, *(cfg[k] for k in CONFIG_NAMES)))
    out += struct.pack("<i", 1 if shared else 0)
    worst = 0.0
    for name, t, rows, cols in tensors:
        if cols is None:
            out += t.tobytes()
            continue
        data, err = quantize_q4_rows(t, rows, cols)
        worst = max(worst, err)
        out += data
        out += b"\0" * (align(len(out)) - len(out))
    print(f"q4: max abs quantization error {worst:.3g}")
    return bytes(out)


def build_q8_checkpoint(cfg, shared, tensors):
    out = bytearray(struct.pack(CONFIG_FORMAT, *(cfg[k] for k in CONFIG_NAMES)))
    out += struct.pack("<i", 1 if shared else 0)
    worst = 0.0
    for name, t, rows, cols in tensors:
        if cols is None:
            out += t.tobytes()
            continue
        scales, q, err = quantize_rows(t, rows, cols)
        worst = max(worst, err)
        out += scales.tobytes()
        out += q.tobytes()
        out += b"\0" * (align(len(out)) - len(out))
    print(f"q8: max abs quantization error {worst:.3g}")
    return bytes(out)


def build_tokenizer(data):
    max_token_length, = struct.unpack_from("<i", data, 0)
    pos = 4
    scores, pieces = [], []
    while pos < len(data):
        score, n = struct.unpack_from("<fi", data, pos)
        pos += 8
        scores.append(score)
        pieces.append(data[pos:pos + n])
        pos += n
    if len(set(pieces)) != len(pieces) or any(b"\0" in p for p in pieces):
        sys.exit("tokenizer pieces must be unique and contain no NUL byte")
    # bytes compare like strcmp() (unsigned), so the firmware's search agrees
    sorted_ids = sorted(range(len(pieces)), key=lambda i: pieces[i])
    offsets, strings = [], bytearray()
    for p in pieces:
        offsets.append(len(strings))
        strings += p + b"\0"
    out = struct.pack("<i", max_token_length)
    out += struct.pack(f"<{len(scores)}f", *scores)
    out += struct.pack(f"<{len(offsets)}I", *offsets)
    out += struct.pack(f"<{len(sorted_ids)}H", *sorted_ids)
    return out + bytes(strings), len(pieces)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", help="llama2.c model .bin (fp32)")
    ap.add_argument("tokenizer", help="llama2.c tokenizer .bin")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--dtype", choices=("q8", "q4", "f32"), default="q8",
                    help="weight format stored in the image (default: %(default)s)")
    ap.add_argument("--max-size", type=lambda s: int(s, 0), default=0x2F0000,
                    help="size of the model partition (default: %(default)#x)")
    args = ap.parse_args()

    with open(args.checkpoint, "rb") as f:
        checkpoint = f.read()
    with open(args.tokenizer, "rb") as f:
        tokenizer = f.read()

    cfg, shared, tensors = read_f32_checkpoint(checkpoint)
    print(", ".join(f"{k}={cfg[k]}" for k in CONFIG_NAMES))
    tokenizer, n_pieces = build_tokenizer(tokenizer)
    if n_pieces != cfg["vocab_size"]:
        sys.exit(f"tokenizer has {n_pieces} pieces, model vocab_size is {cfg['vocab_size']}")
    if args.dtype == "q8":
        checkpoint = build_q8_checkpoint(cfg, shared, tensors)
        fmt = FORMAT_Q8
    elif args.dtype == "q4":
        checkpoint = build_q4_checkpoint(cfg, shared, tensors)
        fmt = FORMAT_Q4
    else:
        fmt = FORMAT_F32

    checkpoint_offset = HEADER_SIZE
    tokenizer_offset = align(checkpoint_offset + len(checkpoint))
    total = tokenizer_offset + len(tokenizer)
    if total > args.max_size:
        sys.exit(f"image is {total} bytes, partition holds {args.max_size}")

    header = struct.pack("<8I", MAGIC, VERSION, total, checkpoint_offset, len(checkpoint),
                         tokenizer_offset, len(tokenizer), fmt)
    header += b"\0" * (HEADER_SIZE - len(header))

    image = bytearray(total)
    image[:HEADER_SIZE] = header
    image[checkpoint_offset:checkpoint_offset + len(checkpoint)] = checkpoint
    image[tokenizer_offset:] = tokenizer
    with open(args.output, "wb") as f:
        f.write(image)
    print(f"wrote {args.output} ({args.dtype}): {total} bytes ({total / args.max_size:.1%} of partition)")


if __name__ == "__main__":
    main()
