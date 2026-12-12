#!/usr/bin/env python3
"""Byte gate: compare the margin bits of two qwen3_reranker_bench dumps.

usage: bytecmp.py A B
A and B are dump files (--out of qwen3_reranker_bench), or directories that
hold one dump per golden set as g120.json, g40.json and long.json. Exits 1
when any margin differs or a pair is missing on either side.
"""
import json
import sys
from pathlib import Path


def pairs(a, b):
    a, b = Path(a), Path(b)
    if a.is_dir():
        return [(a / f"{s}.json", b / f"{s}.json") for s in ("g120", "g40", "long")]
    return [(a, b)]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    bad = 0
    for x_path, y_path in pairs(sys.argv[1], sys.argv[2]):
        x = json.loads(x_path.read_text())
        y = json.loads(y_path.read_text())
        diff = [k for k in x if x[k]["bits"] != y.get(k, {}).get("bits")]
        missing = sorted(set(y) - set(x))
        print(f"{x_path.name}: {len(x)} pairs, {len(diff)} differ"
              + (f" (first {diff[:3]})" if diff else "")
              + (f", {len(missing)} only in {y_path}" if missing else ""))
        bad += len(diff) + len(missing)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
