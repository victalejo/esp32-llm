#!/usr/bin/env python3
"""Merge the code model's sources into one corpus: Spanish request, given signature, body.

Two steps, with tools/pycheck and the translation in between, so that only
what MicroPython runs gets translated:

  build_corpus.py programs gen.jsonl mbpp.jsonl oci.jsonl ... > progs.jsonl
  tools/pycheck/pycheck.py < progs.jsonl > checked.jsonl
  translate.py checked.jsonl -o translated.jsonl     (on a GPU; skips what failed)
  build_corpus.py build translated.jsonl -o corpus/

`programs` keeps rows whose solution pyclean.normalize() accepts, rewrites
the code in its one style and adds the program to check: setup, code and
tests. MBPP's test problems are kept even
when their reference solution is not one plain function (helpers, imports):
the model gets only the statement, the signature and the tests, so all they
need is a reference that MicroPython runs. `build` keeps the rows that
passed and have a Spanish statement (prompt_es; the generator writes its
own), drops repeated (statement, signature) pairs (for the generator, whose
wordings each come with several solutions, repeated (statement, signature,
body)) and any training row that
shares a 10-word run or an assert with an MBPP test problem, and writes
train/validation/test JSONL with prompt (Spanish), signature (the def line
the user is given), body (what the model writes; empty for an MBPP test
problem kept as it was), tests, source and license. The test set is MBPP's test split
plus the generator's held-out test wordings (tell them apart by source); the
validation set is MBPP's, the generator's other held-out wordings and 1% of
the rest.
"""
import argparse
import ast
import hashlib
import json
import re
import sys
import warnings
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from pyclean import normalize


def read_jsonl(paths):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def programs(paths):
    seen = Counter()
    for row in read_jsonl(paths):
        seen["read"] += 1
        got = normalize(row["code"], row["tests"])
        if row["source"] == "mbpp" and row["split"] == "test" and (got is None or len(got[1]) < len(row["tests"])):
            row["signature"] = called_signature(row["code"], row["tests"])
            seen["MBPP test kept as it was"] += 1
        elif got is None or len(got[1]) < 2:
            seen["solution does not fit"] += 1
            continue
        else:
            row["code"], row["tests"] = got[0], got[1]
        setup = row.get("setup") or ""
        row["program"] = (setup + "\n" if setup else "") + row["code"] + "\n".join(row["tests"]) + "\n"
        seen["written"] += 1
        print(json.dumps(row, ensure_ascii=False))
    print(", ".join(f"{k} {v}" for k, v in seen.items()), file=sys.stderr)


def called_signature(code, tests):
    """The def line, annotations dropped, of the function the tests call."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in tests[0]:
            args = node.args
            for a in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]:
                if a is not None:
                    a.annotation = None
            node.body, node.decorator_list, node.returns = [ast.Pass()], [], None
            return ast.unparse(node).split("\n")[0]
    raise ValueError(f"no function called by {tests[0]!r}")


def words(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


def ngrams(text, n=10):
    w = words(text)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)} or {" ".join(w)}


def split_of(row):
    if row["source"] in ("gen", "mbpp"):
        return row["split"]
    h = int(hashlib.sha1(row["id"].encode()).hexdigest(), 16) % 100
    return "validation" if h == 0 else "train"


def build(paths, out_dir):
    rows = [r for r in read_jsonl(paths) if r["check"]["result"] == "pass" and r.get("prompt_es")]
    rows.sort(key=lambda r: split_of(r) != "test")  # a statement seen twice stays in the test set
    test_grams, test_asserts = set(), set()
    for r in rows:
        if r["source"] == "mbpp" and r["split"] == "test":
            test_grams |= ngrams(r["prompt_en"])
            test_asserts |= {re.sub(r"\s+", "", t) for t in r["tests"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    seen, counts = set(), Counter()
    with ExitStack() as stack:
        files = {s: stack.enter_context(open(out_dir / f"{s}.jsonl", "w", encoding="utf-8"))
                 for s in ("train", "validation", "test")}
        for r in rows:
            split = split_of(r)
            if split != "test" and (r.get("prompt_en") and ngrams(r["prompt_en"]) & test_grams
                                    or {re.sub(r"\s+", "", t) for t in r["tests"]} & test_asserts):
                counts["dropped: overlaps MBPP test"] += 1
                continue
            # an MBPP test problem kept as it was: programs() put the called def line in
            # "signature" (the generator's "signature" is its variant key, not a def line)
            if r["source"] == "mbpp" and "signature" in r:
                signature, body = r["signature"], ""
            else:
                signature, body = r["code"].split("\n", 1)
            key = (" ".join(words(r["prompt_es"])), signature)
            if r["source"] == "gen":  # several solutions per wording are the generator's point
                key += (body,)
            if key in seen:
                counts["dropped: repeated statement and signature"] += 1
                continue
            seen.add(key)
            files[split].write(json.dumps({
                "id": r["id"], "source": r["source"], "license": r["license"], "prompt": r["prompt_es"],
                "signature": signature, "body": body, "tests": r["tests"], "setup": r.get("setup") or "",
            }, ensure_ascii=False) + "\n")
            counts[f"{split} {r['source']}"] += 1
    for k, v in sorted(counts.items()):
        print(f"{k}: {v}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("programs", help="normalize the sources and write the programs to check")
    p.add_argument("inputs", nargs="+")
    p = sub.add_parser("build", help="write the corpus from pycheck's output")
    p.add_argument("inputs", nargs="+")
    p.add_argument("-o", "--output", required=True, help="directory")
    args = ap.parse_args()
    if args.cmd == "programs":
        programs(args.inputs)
    else:
        build(args.inputs, Path(args.output))


if __name__ == "__main__":
    main()
