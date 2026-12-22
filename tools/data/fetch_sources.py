# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub", "pyarrow"]
# ///
"""Fetch the permissively licensed code problems used to train the code model.

Writes JSONL, one problem per line: id, source, license, split, prompt_en,
code (a reference solution), tests (assert statements) and setup (code to run
before the tests). Run with `uv run tools/data/fetch_sources.py ...`.

  mbpp -o mbpp.jsonl     MBPP, all 974 problems (CC-BY-4.0)
"""
import argparse
import json
import sys

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

MBPP = "google-research-datasets/mbpp"
MBPP_SPLITS = ["train", "validation", "test", "prompt"]


def fetch_mbpp():
    for split in MBPP_SPLITS:
        path = hf_hub_download(MBPP, f"full/{split}-00000-of-00001.parquet", repo_type="dataset")
        for row in pq.read_table(path).to_pylist():
            yield {
                "id": f"mbpp/{row['task_id']}",
                "source": "mbpp",
                "license": "CC-BY-4.0",
                # MBPP's own 10 "prompt" problems are few-shot examples: train on them
                "split": "train" if split == "prompt" else split,
                "prompt_en": row["text"].strip(),
                "code": row["code"].replace("\r\n", "\n").strip() + "\n",
                "tests": row["test_list"],
                "setup": row["test_setup_code"].strip(),
            }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("mbpp", help="MBPP, all splits")
    p.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    rows = {"mbpp": fetch_mbpp}[args.cmd]()
    n = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} problems to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
