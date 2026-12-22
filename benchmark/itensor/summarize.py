#!/usr/bin/env python3
"""Summarize completed benchmark runs and first passages of energy targets."""

import argparse
import json
import re
from pathlib import Path


def load_runs(case):
    for path in sorted(case.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
        if not rows or rows[-1].get("type") != "summary":
            continue
        timing = path.with_suffix(".time").read_text()
        if not re.search(r"Exit status: 0\s*$", timing):
            continue
        sweeps = [row for row in rows if row.get("type") == "sweep"]
        if not sweeps:
            continue
        yield path.stem, sweeps, timing


def crossing(sweeps, target):
    elapsed = 0.0
    for sweep in sweeps:
        elapsed += sweep["seconds"]
        if sweep["energy"] <= target:
            return f"{elapsed:.3f} ({sweep['sweep']})"
    return "—"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--target", nargs="*", type=float, default=[])
    args = parser.parse_args()
    headers = ["run", "sweeps", "DMRG s", "energy", "cap", "RSS MiB"]
    headers.extend(f"E ≤ {t:g} s (sweep)" for t in args.target)
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join("---" for _ in headers) + "|")
    for name, sweeps, timing in load_runs(args.case):
        memory = int(re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", timing).group(1))
        total = sum(s["seconds"] for s in sweeps)
        row = [name, str(len(sweeps)), f"{total:.3f}", f"{sweeps[-1]['energy']:.9f}",
               str(max(s["max_states"] for s in sweeps)), f"{memory / 1024:.1f}"]
        row.extend(crossing(sweeps, t) for t in args.target)
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
