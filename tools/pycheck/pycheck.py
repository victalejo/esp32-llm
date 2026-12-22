#!/usr/bin/env python3
"""Checks Python programs the way the board does.

On the Mac with build/pycheck (fast, limits a bit stricter than the board's,
for filtering data), or on the board itself through its /check endpoint (exact,
one program at a time):

    tools/pycheck/pycheck.py [--board http://esp32-llm.local] < in.jsonl > out.jsonl

Each input line is a JSON object with a "program": a function and its asserts.
The output repeats it, in the same order, with a "check" object added: result
(pass, fail, error, steps, timeout, nomem), steps, heap, time_us, message.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.parse
from collections import Counter

BIN = pathlib.Path(__file__).resolve().parent / "build" / "pycheck"
MAX_BYTES = 4096  # WEB_CHECK_MAX in main/web.h: longer programs never reach the board


def parse(line: str) -> dict:
    result, steps, heap, time_us, message = line.rstrip("\n").split("\t", 4)
    return {"result": result, "steps": int(steps), "heap": int(heap), "time_us": int(time_us), "message": message}


def too_long(program: str) -> dict | None:
    if len(program.encode()) <= MAX_BYTES:
        return None
    return {"result": "error", "steps": 0, "heap": 0, "time_us": 0, "message": f"longer than {MAX_BYTES} bytes"}


def check_mac(program: str) -> dict:
    out = subprocess.run([BIN], input=program.encode(), capture_output=True, check=True, timeout=60)
    return parse(out.stdout.decode())


class Board:
    """The board's /check over one keep-alive connection; it runs one check at a time."""

    def __init__(self, url: str):
        u = urllib.parse.urlsplit(url)
        self.host, self.port = u.hostname, u.port or 80
        self.conn = None

    def check(self, program: str) -> dict:
        for attempt in range(5):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(self.host, self.port, timeout=30)
                self.conn.request("POST", "/check", body=program.encode())
                resp = self.conn.getresponse()
                body = resp.read().decode()
                if resp.status == 200:
                    return parse(body)
                if resp.status != 503:  # 503: busy with a story, try again
                    raise RuntimeError(f"/check answered {resp.status}: {body}")
            except (OSError, http.client.HTTPException):
                if self.conn is not None:
                    self.conn.close()
                self.conn = None
            time.sleep(0.5 * 2**attempt)
        raise RuntimeError("the board does not answer")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", help="base URL of the board, e.g. http://esp32-llm.local")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="parallel checks on the Mac")
    args = ap.parse_args()

    rows = [json.loads(line) for line in sys.stdin if line.strip()]
    if args.board:
        board = Board(args.board)
        checks = (too_long(r["program"]) or board.check(r["program"]) for r in rows)
    else:
        if not BIN.exists():
            sys.exit(f"{BIN} missing: run tools/pycheck/build.sh")
        pool = concurrent.futures.ThreadPoolExecutor(args.jobs)
        checks = pool.map(lambda r: too_long(r["program"]) or check_mac(r["program"]), rows)
    counts = Counter()
    for row, check in zip(rows, checks):
        counts[check["result"]] += 1
        print(json.dumps({**row, "check": check}, ensure_ascii=False), flush=True)
    print(", ".join(f"{k} {v}" for k, v in counts.most_common()), file=sys.stderr)


if __name__ == "__main__":
    main()
