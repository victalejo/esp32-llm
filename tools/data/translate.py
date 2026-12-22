# /// script
# requires-python = ">=3.10"
# dependencies = ["transformers", "torch", "sentencepiece", "sacremoses"]
# ///
"""Translate the problems' statements from English to Spanish with Opus-MT.

Adds prompt_es to each JSONL row, translating prompt_en with
Helsinki-NLP/opus-mt-tc-big-en-es (CC-BY-4.0: credit it), which on MBPP gets
"even" (par), "bitwise" (bit a bit) and "float" (flotante) right where the
smaller opus-mt-en-es does not. "Python function" goes in as "function", or
it comes out as "función de pitón". Code in backticks and quoted
literals are swapped for placeholders first and put back after, so names and
the strings the tests expect stay as they are; a statement whose placeholders
do not all come back gets no prompt_es. Statements are cut into sentences,
which is what the model was trained on, and each distinct sentence is
translated once. Rows that tools/pycheck failed are copied untranslated.
It needs a GPU to be quick: run it on Colab.

  translate.py mbpp.jsonl -o mbpp_es.jsonl
"""
import argparse
import json
import re
import sys
import time

import torch
from transformers import MarianMTModel, MarianTokenizer

MODEL = "Helsinki-NLP/opus-mt-tc-big-en-es"
# `code`, and 'quoted' or "quoted" text that does not start or end inside a word (don't, users')
SPAN = re.compile(r"`[^`\n]+`|(?<!\w)'[^'\n]{1,80}?'(?!\w)|(?<!\w)\"[^\"\n]{1,80}?\"(?!\w)")
PLACEHOLDER = "[{}]"
SENTENCE_END = re.compile(r"(?<=[.!?:])\s+(?=[A-Z\[(])")


PYTHON_FUNCTION = re.compile(r"\b[Pp]ython (function|program|script)")


def protect(text):
    """The text with its spans replaced by numbered placeholders, and the spans."""
    text = PYTHON_FUNCTION.sub(r"\1", text)
    spans = []

    def swap(m):
        spans.append(m.group(0))
        return PLACEHOLDER.format(len(spans) - 1)

    return SPAN.sub(swap, text), spans


def restore(text, spans):
    for i, span in enumerate(spans):
        mark = PLACEHOLDER.format(i)
        if text.count(mark) != 1:
            return None
        text = text.replace(mark, span)
    return re.sub(r"(^|[.!?]\s+)Escriba\b", r"\1Escribe", text)  # tú, as in the generated problems


def pieces(text):
    """Split into translatable sentences and the separators between them."""
    out = []
    for line in re.split(r"(\n+)", text):
        if not line or line.startswith("\n"):
            out.append((False, line))
            continue
        for i, sentence in enumerate(SENTENCE_END.split(line)):
            if i:
                out.append((False, " "))
            out.append((True, sentence))
    return out


def translate_all(sentences, batch_size, beams):
    tok = MarianTokenizer.from_pretrained(MODEL)
    model = MarianMTModel.from_pretrained(MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    if device == "cuda":
        model = model.half()
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    out = [None] * len(sentences)
    start = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([sentences[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=512).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, num_beams=beams, max_length=min(512, 2 * enc["input_ids"].shape[1] + 16))
        for i, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = text
        done = b + len(idx)
        if (b // batch_size) % 50 == 0 or done == len(order):
            rate = done / (time.time() - start)
            print(f"{done}/{len(order)} sentences, {rate:.0f}/s", file=sys.stderr, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--limit", type=int, default=0, help="only the first rows")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--beams", type=int, default=4)
    args = ap.parse_args()

    rows = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if args.limit and len(rows) >= args.limit:
                break

    plans, index = [], {}
    for row in rows:
        if row.get("check", {}).get("result", "pass") != "pass" or not row.get("prompt_en"):
            plans.append(None)
            continue
        text, spans = protect(row["prompt_en"])
        parts = [(index.setdefault(s, len(index)) if is_text else None, s) for is_text, s in pieces(text)]
        plans.append((parts, spans))
    sentences = list(index)
    todo = sum(p is not None for p in plans)
    print(f"{todo} statements to translate, {len(sentences)} distinct sentences", file=sys.stderr, flush=True)
    translated = translate_all(sentences, args.batch, args.beams)

    lost = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for row, plan in zip(rows, plans):
            if plan is None:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                continue
            parts, spans = plan
            text = "".join(translated[i] if i is not None else s for i, s in parts)
            es = restore(text, spans)
            if es is None:
                lost += 1
            else:
                row["prompt_es"] = es
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {args.output}; {lost} lost a placeholder and have no prompt_es",
          file=sys.stderr)


if __name__ == "__main__":
    main()
