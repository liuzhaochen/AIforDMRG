#!/usr/bin/env python3
"""Inspect the operation graph in a version-1 DMRG local capture.

Run on the cluster. Counts and byte models are structural estimates, not
measurements of runtime or cache/memory traffic.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import struct


def inspect(path):
    data = memoryview(Path(path).read_bytes())
    pos = 0

    def read(fmt):
        nonlocal pos
        fmt = '<' + fmt
        values = struct.unpack_from(fmt, data, pos)
        pos += struct.calcsize(fmt)
        return values[0] if len(values) == 1 else values

    magic, version, vector = read('QIi')
    if magic != 0x314d524447464941 or version != 1 or vector < 1:
        raise ValueError('unsupported capture')
    blocks = [read('iiiiiiQ') for _ in range(read('Q'))]
    matrices = []
    kinds = []
    for _ in range(read('Q')):
        m, n = read('ii')
        vals = read(str(m*n) + 'd')
        if not isinstance(vals, tuple):
            vals = (vals,)
        matrices.append((m,n))
        if m == n == 1:
            kind = 'scalar'
        elif m == n and all(vals[i+j*m] == (1.0 if i == j else 0.0)
                            for j in range(n) for i in range(m)):
            kind = 'exact_identity'
        elif m == n and all(vals[i+j*m] == 0.0
                            for j in range(n) for i in range(m) if i != j):
            kind = 'exact_diagonal'
        else:
            kind = 'general'
        kinds.append(kind)
    ops = [read('iiQQd') for _ in range(read('Q'))]
    assert pos + vector*16 == len(data)

    def products(op, mode):
        l,r,x,y,alpha = op
        lo,li = matrices[l]
        ro,ri = matrices[r]
        fa,fb = 2*lo*li*ri + 2*lo*ri*ro, 2*li*ri*ro + 2*lo*li*ro
        lf = mode == 'left' or (mode == 'per_term' and fa <= fb)
        if lf:
            return ('left',l,x,ri), ('left',r,y,lo), (lo,ri,li), (lo,ro,ri)
        return ('right',r,x,li), ('right',l,y,ro), (li,ro,ri), (lo,ro,li)

    # Sum per-operation GEMM-level operands, temporaries and outputs. The
    # estimate assumes each logical matrix read/write is counted once per
    # call, with no reuse across calls. It is not actual DRAM traffic.
    def gemm_counts(shape, accumulation):
        m,n,k = shape
        return 2*m*n*k, (m*k+k*n+m*n*(2 if accumulation else 1))*8

    shapes = Counter()
    baseline_f = baseline_bytes = 0
    op_types = Counter()
    pair_dims = {}
    raw_kron_elements = 0
    term_coeffs = defaultdict(list)
    for op in ops:
        a,b,first,second = products(op, 'per_term')
        for s,acc in [(first,False),(second,True)]:
            f,q = gemm_counts(s,acc)
            baseline_f += f
            baseline_bytes += q
            shapes[s] += 1
        l,r,x,y,alpha = op
        op_types[kinds[l]] += 1
        op_types[kinds[r]] += 1
        lo,li = matrices[l]
        ro,ri = matrices[r]
        elems = (lo*ro)*(li*ri)
        raw_kron_elements += elems
        if (x,y) in pair_dims:
            assert pair_dims[x,y] == elems
        pair_dims[x,y] = elems
        term_coeffs[l,r,x,y].append(alpha)

    merged = [(*key, math.fsum(vals)) for key,vals in term_coeffs.items()
              if math.fsum(vals) != 0.0]

    def model_reuse(mode):
        first_nodes = {}
        second_groups = defaultdict(list)
        for op in merged:
            a,b,f,s = products(op,mode)
            first_nodes[a] = f
            second_groups[b].append((a,s,op[-1]))
        f_first = sum(gemm_counts(s,False)[0] for s in first_nodes.values())
        f_second = sum(gemm_counts(s,True)[0]
                       for group in second_groups.values() for _,s,_ in group)
        # In a second pass group same output and outer operator. Weighted
        # intermediate sums cost up to two operations per element and input.
        f_sum = f_outer = 0
        for group in second_groups.values():
            a,s,alpha = group[0]
            m,n,k = s
            outer_input_size = m*k if a[0] == 'left' else k*n
            if len(group) > 1:
                f_sum += 2*outer_input_size*len(group)
            f_outer += gemm_counts(s,True)[0]
        return dict(first_calls=len(first_nodes),
                    second_calls=len(merged),
                    first_reuse_flops=f_first+f_second,
                    grouped_outer_calls=len(second_groups),
                    grouped_flops_estimate=f_first+f_sum+f_outer,
                    all_first_intermediate_bytes=8*sum(m*n for m,n,k in first_nodes.values()))

    elements = sum(pair_dims.values())
    out_count = Counter(y for l,r,x,y,alpha in merged)
    return dict(capture=str(path),vector_size=vector,blocks=len(blocks),
                matrices=len(matrices),terms=len(ops),merged_terms=len(merged),
                gemm_calls=sum(shapes.values()),distinct_shapes=len(shapes),
                shape_histogram_top10=[dict(m=s[0],n=s[1],k=s[2],calls=count)
                                       for s,count in shapes.most_common(10)],
                shape_histogram_top10_by_flops=[dict(m=s[0],n=s[1],k=s[2],calls=count,flops=gemm_counts(s,False)[0]*count)
                    for s,count in sorted(shapes.items(),key=lambda z:gemm_counts(z[0],False)[0]*z[1],reverse=True)[:10]],
                gemm_calls_all_dims_le_8=sum(c for s,c in shapes.items() if max(s)<=8),
                gemm_calls_min_dim_1=sum(c for s,c in shapes.items() if min(s)==1),
                gemm_max_dimension=max(max(s) for s in shapes),
                baseline_flops=baseline_f,logical_bytes_no_inter_call_reuse=baseline_bytes,
                environment_bytes=8*sum(m*n for m,n in matrices),
                vector_pair_bytes=16*vector,
                expected_descriptor_bytes=48*len(ops),
                matrix_kinds=dict(Counter(kinds)),
                matrix_operand_kinds=dict(op_types),
                grouped_plans={mode:model_reuse(mode) for mode in ('per_term','left','right')},
                explicit_effective_blocks=dict(pairs=len(pair_dims),dense_elements=elements,
                    numeric_bytes=8*elements,matvec_flops=2*elements,
                    kron_element_products_before_merging=raw_kron_elements),
                output_blocks_written=len(out_count),
                terms_per_output_max=max(out_count.values()),
                terms_per_output_min=min(out_count.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', nargs='+')
    args = parser.parse_args()
    for path in args.capture:
        print(json.dumps(inspect(path),sort_keys=True))
