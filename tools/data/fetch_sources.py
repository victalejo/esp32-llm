# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub", "pyarrow"]
# ///
"""Fetch the permissively licensed code problems used to train the code model.

Writes JSONL, one problem per line: id, source, license, split, prompt_en,
code (a reference solution), tests (assert statements) and setup (code to run
before the tests). Run with `uv run tools/data/fetch_sources.py ...`.

  mbpp -o mbpp.jsonl        MBPP, all 974 problems (CC-BY-4.0), as published
  acecode -o ace.jsonl      AceCode-87K (MIT), ~1 GB to download
  oci -o oci.jsonl          OpenCodeInstruct (CC-BY-4.0), ~7 GB: run it on Colab

acecode and oci keep only problems whose solution pyclean.normalize() reduces
to a single function with no imports, with the code in that form and at least
two tests left. The solutions kept come from models whose licences let their
output train other models: AceCode's Qwen2.5-Coder and Mistral-7B-Instruct-v0.3
completions (not CodeLlama's or Llama 3.1's) and OpenCodeInstruct's own, which
come from Qwen2.5-Coder-32B-Instruct. Whether MicroPython runs them is
tools/pycheck's job, later.
"""
import argparse
import json
import multiprocessing
import re
import sys
from collections import Counter

import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from pyclean import normalize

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


ACECODE = "TIGER-Lab/AceCode-87K"
# completions from Apache-2.0 models: Qwen2.5-Coder-7B/32B-Instruct, Mistral-7B-Instruct-v0.3
ACECODE_MODELS = {"qwen_coder_2.5", "qwen_coder_2.5_32b", "mistral_instruct_v3"}
OCI = "nvidia/OpenCodeInstruct"

MAX_PROMPT = 1200  # characters; build_corpus.py cuts tighter
MAX_CODE = 1500
MIN_TESTS = 2
MAX_TESTS = 10  # hidden tests need only a few, and the board takes programs up to 4 KB

stats = Counter()


def parquet_files(repo):
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))


def fits(prompt, code, tests):
    return len(prompt) <= MAX_PROMPT and len(code) <= MAX_CODE and len(tests) >= MIN_TESTS


def acecode_shard(name):
    """The problems kept from one of AceCode's parquet files, and how many rows it had."""
    table = pq.read_table(hf_hub_download(ACECODE, name, repo_type="dataset"),
                          columns=["id", "question", "test_cases", "inferences"])
    kept = []
    for row in table.to_pylist():
        best = None
        for inf in row["inferences"]:
            if inf["model_name"] not in ACECODE_MODELS or inf["pass_rate"] < 1:
                continue
            got = normalize(inf["completion"], row["test_cases"])
            if got and (best is None or len(got[0]) < len(best[0][0])):
                best = got, inf["model_name"]
        if best is None:
            continue
        (code, tests, _), model = best
        prompt = row["question"].strip()
        tests = tests[:MAX_TESTS]
        if fits(prompt, code, tests):
            kept.append({"id": f"acecode/{row['id']}", "source": "acecode", "license": "MIT", "split": "train",
                         "prompt_en": prompt, "code": code, "tests": tests, "setup": "", "solution_by": model})
    return kept, table.num_rows


CODE_BLOCK = re.compile(r"```(?:python|py)?\n(.*?)```", re.DOTALL)
# where OpenCodeInstruct's statements turn from the task into its formal parts
SECTION = re.compile(r"^\s*(\*\*|#+ |Input|Output|Constraints|Example|Sample|```)", re.IGNORECASE)


def oci_task(text):
    """The opening paragraphs of a statement, before **Input:**, **Sample Input:** and the like."""
    kept = []
    for para in text.strip().split("\n\n"):
        if SECTION.match(para):
            break
        kept.append(para.strip())
    return "\n\n".join(kept)


def oci_shard(name):
    """The problems kept from one of OpenCodeInstruct's parquet files, and how many rows it had."""
    table = pq.read_table(hf_hub_download(OCI, name, repo_type="dataset"),
                          columns=["id", "input", "output", "unit_tests", "average_test_score"])
    scanned = table.num_rows
    table = table.filter(pc.equal(table["average_test_score"], 1.0))
    kept = []
    for row in table.to_pylist():
        block = CODE_BLOCK.search(row["output"])
        prompt = oci_task(row["input"])
        if not block or not prompt:
            continue
        got = normalize(block.group(1), json.loads(row["unit_tests"]))
        if got is None:
            continue
        code, tests = got[0], got[1][:MAX_TESTS]
        if fits(prompt, code, tests):
            kept.append({"id": f"oci/{row['id']}", "source": "oci", "license": "CC-BY-4.0", "split": "train",
                         "prompt_en": prompt, "code": code, "tests": tests, "setup": ""})
    return kept, scanned


def fetch_filtered(repo, shard, limit, jobs):
    """Run shard() over the repo's parquet files, in `jobs` processes, in order."""
    names = parquet_files(repo)
    if limit:
        names = names[:1]
    with multiprocessing.Pool(jobs) as pool:
        for i, (kept, scanned) in enumerate(pool.imap(shard, names), 1):
            stats["scanned"] += scanned
            print(f"{repo}: {i}/{len(names)} files, {stats['scanned']} rows", file=sys.stderr, flush=True)
            yield from kept[:limit] if limit else kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, text in [("mbpp", "MBPP, all splits"), ("acecode", "AceCode-87K, filtered"),
                      ("oci", "OpenCodeInstruct, filtered")]:
        p = sub.add_parser(cmd, help=text)
        p.add_argument("-o", "--output", required=True)
        if cmd != "mbpp":
            p.add_argument("--limit", type=int, default=0, help="first file only, at most this many problems")
            p.add_argument("--jobs", type=int, default=1, help="files processed at once")
    args = ap.parse_args()

    if args.cmd == "mbpp":
        rows = fetch_mbpp()
    else:
        repo, shard = {"acecode": (ACECODE, acecode_shard), "oci": (OCI, oci_shard)}[args.cmd]
        rows = fetch_filtered(repo, shard, args.limit, args.jobs)
    n = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    scanned = f" (of {stats['scanned']} scanned)" if stats["scanned"] else ""
    print(f"wrote {n} problems{scanned} to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
