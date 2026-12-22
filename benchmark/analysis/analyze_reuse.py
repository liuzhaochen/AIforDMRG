#!/usr/bin/env python3
"""Measure reuse across complete two-sided contractions in a recorded plan."""
import argparse
from collections import defaultdict, Counter
import json
import math
import numpy as np
from analyze_graph import Analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture")
    args = parser.parse_args()
    a = Analysis(args.capture)
    buckets = defaultdict(list)
    for l, r, x, y, w in a.normalized:
        if l not in a.identity and r not in a.identity:
            buckets[l, r].append((x, y, w))
    shapes = Counter()
    potential = 0
    repeated_outer = 0
    repeated_bytes = 0
    rank_savings = 0
    rank_groups = 0
    for (l, r), ts in buckets.items():
        inputs = sorted({x for x, _, _ in ts})
        outputs = sorted({y for _, y, _ in ts})
        if len(ts) < 2:
            continue
        ii = {x: j for j, x in enumerate(inputs)}
        oi = {y: j for j, y in enumerate(outputs)}
        coeff = np.zeros((len(outputs), len(inputs)))
        for x, y, w in ts:
            coeff[oi[y], ii[x]] += w
        rank = int(np.linalg.matrix_rank(coeff))
        shapes[len(inputs), len(outputs), rank] += 1
        fl = min(sum(a.costs((l, r, ts[0][0], ts[0][1], 1), d)[:2]) for d in (True, False))
        m, n = a.blocks[inputs[0]]
        M, N = a.blocks[outputs[0]]
        # Upper opportunity: all existing products in this group versus
        # rank(C) complete products. The current schedule already shares
        # some inner and outer products, so this is not a net estimate.
        candidate = rank * (fl + 2 * len(inputs) * m * n + 2 * len(outputs) * M * N)
        potential += max(0, len(ts) * fl - candidate)
        if rank < min(len(inputs), len(outputs)):
            rank_groups += 1
            rank_savings += max(0, min(len(inputs), len(outputs)) * fl - candidate)
        for x in inputs:
            k = sum(1 for z, _, _ in ts if z == x)
            if k > 1:
                repeated_outer += (k-1)*min(a.costs((l,r,x,outputs[0],1),d)[1] for d in (True,False))
                repeated_bytes += 8*M*N*(k+1)
    print(json.dumps(dict(path=args.capture, terms=len(a.normalized), matrix_pairs=len(buckets),
                          repeated_outer_flops=repeated_outer, repeated_output_bytes=repeated_bytes,
                          two_sided_naive_savings=potential, rank_deficient_groups=rank_groups,
                          extra_rank_savings=rank_savings, multiplicities=[dict(inputs=i,outputs=o,rank=r,count=n)
                              for (i,o,r),n in sorted(shapes.items())])))
if __name__ == "__main__":
    main()
