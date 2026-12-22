#!/usr/bin/env python3
"""Screen numerical dependencies of projected MPO matrices in real captures."""
import argparse
from collections import defaultdict
import json
import mmap
import struct

import numpy as np


def analyze(path, individual=False):
    with open(path, "rb") as stream:
        data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        pos = 0

        def read(fmt):
            nonlocal pos
            result = struct.unpack_from("<" + fmt, data, pos)
            pos += struct.calcsize("<" + fmt)
            return result[0] if len(result) == 1 else result

        assert read("Q") == 0x314d524447464941 and read("I") == 1
        size = read("i")
        blocks = {}
        for _ in range(read("Q")):
            p, q, l, r, m, n, offset = read("iiiiiiQ")
            blocks[offset] = ((p, l), (q, r), m, n)
        matrices = []
        identity = set()
        for j in range(read("Q")):
            m, n = read("ii")
            a = np.frombuffer(data, dtype="<f8", count=m*n, offset=pos).reshape((m, n), order="F")
            pos += 8*m*n
            if m == n:
                v = float(a[0, 0])
                error = np.max(np.abs(a - v*np.eye(m)))
                if error <= 256*np.finfo(float).eps*max(abs(v), np.max(np.abs(a))):
                    identity.add(j)
            matrices.append(a)
        groups, inputs = defaultdict(set), defaultdict(set)
        matrix_work = defaultdict(int)
        terms = read("Q")
        for _ in range(terms):
            l, r, x, y, w = read("iiQQd")
            for side, mat in enumerate((l, r)):
                if mat in identity or w == 0:
                    continue
                key = (side, blocks[x][side], blocks[y][side])
                groups[key].add(mat)
                inputs[(key, x)].add(mat)
                m, n = matrices[mat].shape
                other = max(blocks[x][3 if side==0 else 2], blocks[y][3 if side==0 else 2])
                matrix_work[mat] += 2*m*n*other
        assert pos + 16*size == len(data)

        if individual:
            # A factorization A_(m,n)=U_(m,r)V_(r,n) only reduces
            # multiplication work if r < mn/(m+n). A column submatrix
            # with sufficient smallest singular value rules that out.
            threshold = 1e-12
            checked, full, viable, zero = 0, 0, 0, 0
            savings, total = 0., 0
            examples = []
            for j, a in enumerate(matrices):
                if j in identity or j not in matrix_work:
                    continue
                m, n = a.shape
                limit = (m*n + m+n-1)//(m+n)
                if limit < 1:
                    continue
                total += matrix_work[j]
                checked += 1
                norm = np.linalg.norm(a)
                if not norm:
                    rank = 0
                    zero += 1
                else:
                    q = a if m >= n else a.T
                    # By interlacing, these singular values lower-bound
                    # the corresponding singular values of the full A.
                    ids = np.linspace(0, q.shape[1]-1, limit, dtype=int)
                    r = np.linalg.qr(q[:, ids], mode="r")
                    s = np.linalg.svd(r, compute_uv=False)
                    if s[-1] > threshold*norm:
                        continue
                    full += 1
                    s = np.linalg.svd(a, compute_uv=False)
                    rank = int(np.count_nonzero(s > threshold*s[0]))
                if rank*(m+n) < m*n:
                    viable += 1
                    gain = matrix_work[j]*(1-rank*(m+n)/(m*n))
                    savings += gain
                    examples.append(dict(matrix=j, shape=[m,n], rank=rank, naive_flops_saved=gain))
            examples.sort(key=lambda x:x["naive_flops_saved"], reverse=True)
            return dict(path=path, terms=terms, fixed_matrices=len(matrices), identities=len(identity),
                        threshold=threshold, tested=checked, full_svd=full, zero=zero,
                        viable=viable, raw_flops=total, raw_flops_savings_upper=savings, largest=examples[:10])

        thresholds = [1e-12, 1e-8, 1e-4]
        ranks = {}

        def spectrum(ids):
            ids = tuple(sorted(ids))
            if ids in ranks:
                return ranks[ids]
            mat = np.column_stack([matrices[i].ravel(order="F") for i in ids])
            norms = np.linalg.norm(mat, axis=0)
            nonzero = norms > 0
            mat = mat[:, nonzero]
            if mat.shape[1]:
                mat /= norms[nonzero]
                # QR before SVD avoids squaring the condition number.
                r = np.linalg.qr(mat, mode="r")
                s = np.linalg.svd(r, compute_uv=False)
                rank = [int(np.count_nonzero(s > t*s[0])) for t in thresholds]
                smallest = float(s[-1]/s[0]) if len(s)==len(ids) else 0.
            else:
                rank, smallest = [0]*len(thresholds), 0.
            ranks[ids] = rank, smallest
            return rank, smallest

        result = []
        for side in range(2):
            tested, count, removed = 0, 0, [0]*len(thresholds)
            least = 1.
            for key, ids in groups.items():
                if key[0] != side or len(ids) < 2:
                    continue
                rank, smallest = spectrum(ids)
                tested += 1
                count += len(ids)
                least = min(least, smallest)
                for j, r in enumerate(rank):
                    removed[j] += len(ids)-r
            flops, savings = 0, [0]*len(thresholds)
            for (key, x), ids in inputs.items():
                if key[0] != side:
                    continue
                m, n = matrices[next(iter(ids))].shape
                other = blocks[x][3 if side==0 else 2]
                cost = 2*m*n*other
                flops += len(ids)*cost
                if len(ids) < 2:
                    continue
                rank, _ = spectrum(ids)
                for j, r in enumerate(rank):
                    savings[j] += (len(ids)-r)*cost
            result.append(dict(side="left" if side==0 else "right", multi_matrix_groups=tested,
                               matrices=count, smallest_relative_singular=least,
                               removed=removed, inner_flops=flops, inner_flops_savings_upper=savings))
        return dict(path=path, terms=terms, fixed_matrices=len(matrices), identities=len(identity),
                    thresholds=thresholds, sides=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+")
    parser.add_argument("--individual", action="store_true", help="screen profitable low-rank factorizations of individual fixed matrices")
    args = parser.parse_args()
    for path in args.captures:
        print(json.dumps(analyze(path, args.individual)), flush=True)
