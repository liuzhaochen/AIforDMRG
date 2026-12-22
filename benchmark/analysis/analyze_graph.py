#!/usr/bin/env python3
"""Model exact contraction-graph transformations on recorded HF operators."""
import argparse
from collections import Counter, defaultdict, deque
import json
import math
import struct
from pathlib import Path

import numpy as np


def load_capture(path):
    data = memoryview(Path(path).read_bytes())
    pos = 0

    def read(fmt):
        nonlocal pos
        values = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return values[0] if len(values) == 1 else values

    assert read("Q") == 0x314d524447464941 and read("I") == 1
    size = read("i")
    blocks, labels = {}, {}
    for _ in range(read("Q")):
        p, q, l, r, m, n, offset = read("iiiiiiQ")
        blocks[offset] = (m, n)
        labels[offset] = ((p,l),(q,r))
    matrices, scales = [], []
    for _ in range(read("Q")):
        m, n = read("ii")
        values = np.frombuffer(data, dtype="<f8", count=m*n, offset=pos).reshape((m, n), order="F")
        pos += 8*m*n
        scale = None
        if m == n:
            diagonal = values[0, 0]
            error = np.max(np.abs(values-diagonal*np.eye(m)))
            if error <= 256*np.finfo(float).eps*max(abs(diagonal), np.max(np.abs(values))):
                scale = float(diagonal)
        matrices.append((m,n))
        scales.append(scale)
    terms = [read("iiQQd") for _ in range(read("Q"))]
    assert pos+16*size == len(data)
    return blocks, labels, matrices, scales, terms


def minimum_cut(vertices, arcs):
    graph = [[] for _ in range(vertices)]
    for i, j, capacity in arcs:
        graph[i].append([j,capacity,len(graph[j])])
        graph[j].append([i,0,len(graph[i])-1])
    total = 0
    while True:
        level = [-1]*vertices
        level[0] = 0
        queue = deque([0])
        while queue:
            i = queue.popleft()
            for j,c,_ in graph[i]:
                if c and level[j]<0:
                    level[j]=level[i]+1
                    queue.append(j)
        if level[1]<0:
            return total
        cursor = [0]*vertices

        def push(i, bound):
            if i==1:
                return bound
            while cursor[i]<len(graph[i]):
                edge=graph[i][cursor[i]]
                j,c,r=edge
                if c and level[j]==level[i]+1:
                    flow=push(j,min(bound,c))
                    if flow:
                        edge[1]-=flow
                        graph[j][r][1]+=flow
                        return flow
                cursor[i]+=1
            return 0

        while True:
            flow=push(0,1<<60)
            if not flow:
                break
            total+=flow


class Analysis:
    def __init__(self, path):
        self.blocks, self.labels, matrices, scales, terms = load_capture(path)
        self.shape = dict(enumerate(matrices))
        self.identity = {i for i, s in enumerate(scales) if s is not None}
        self.terms = terms
        normalized = defaultdict(list)
        for l,r,x,y,a in terms:
            if l in self.identity:
                a *= scales[l]
                l = ("I",self.shape[l][0])
                self.shape[l] = (l[1],l[1])
                self.identity.add(l)
            if r in self.identity:
                a *= scales[r]
                r = ("I",self.shape[r][0])
                self.shape[r] = (r[1],r[1])
                self.identity.add(r)
            normalized[l,r,x,y].append(a)
        self.normalized = [(*key, math.fsum(v)) for key,v in normalized.items() if math.fsum(v)]

    def costs(self, t, left):
        l,r,x,y,a = t
        m,n = self.blocks[x]
        M,N = self.blocks[y]
        ld = lambda k: (k+3)//4*4
        if left:
            inner = 2*ld(M)*n*(1 if l in self.identity else m)
            outer = 0 if r in self.identity else 2*ld(M)*N*n
            sz = ld(M)*n
        else:
            inner = 2*ld(m)*N*(1 if r in self.identity else n)
            outer = 0 if l in self.identity else 2*ld(M)*N*m
            sz = ld(m)*N
        return inner,outer,sz

    def groups(self, terms, left):
        result = defaultdict(list)
        for t in terms:
            l,r,x,y,a = t
            result[(r if left else l,y)].append(t)
        return result

    def stats(self, terms, left):
        groups = self.groups(terms,left)
        first = defaultdict(list)
        sums = defaultdict(list)
        inner = outer = 0
        input_sum_savings = 0
        input_sum_groups = 0
        for g in groups.values():
            cost, outer_cost, sz = self.costs(g[0],left)
            outer += outer_cost
            inner_cost = 0
            key = []
            inputs = defaultdict(list)
            for t in g:
                l,r,x,y,a = t
                cost, _, sz = self.costs(t,left)
                inner += cost
                inner_cost += cost
                mat = l if left else r
                if mat not in self.identity:
                    first[mat,x].append((cost,sz))
                    inputs[mat].append((cost,sz,self.blocks[x]))
                key.append((mat,x,a))
            for entries in inputs.values():
                if len(entries)>1:
                    c,_,(m,n)=entries[0]
                    saving=(len(entries)-1)*c-2*len(entries)*m*n
                    if saving>0:
                        input_sum_savings+=saving
                        input_sum_groups+=1
            key = tuple(sorted(key,key=repr))
            sums[key].append((inner_cost,sz))
        cached_flop = sum(max(0,(len(v)-1)*v[0][0]-2*len(v)*v[0][1]) for v in first.values() if len(v)>1)
        group_cache = sum(max(0,(len(v)-1)*v[0][0]-2*len(v)*v[0][1]) for v in sums.values() if len(v)>1)
        return dict(groups=len(groups),inner=inner,outer=outer,flops=inner+outer,
                    reusable_inner=sum(len(v)>1 for v in first.values()),
                    inner_cache_savings=cached_flop,group_cache_savings=group_cache,
                    input_sum_savings=input_sum_savings,input_sum_groups=input_sum_groups,
                    cache_bytes=8*sum(v[0][1] for v in first.values() if len(v)>1),
                    group_cache_bytes=8*sum(v[0][1] for v in sums.values() if len(v)>1))

    def combine(self, terms, left):
        # A fixed matrix combination can be reused by several physical pairs.
        groups = defaultdict(list)
        for l,r,x,y,a in terms:
            groups[(l if left else r,x,y)].append((r if left else l,a))
        result = []
        new = set()
        for (mat,x,y),v in groups.items():
            if len(v)==1:
                other,a = v[0]
            else:
                a = max(v,key=lambda z:abs(z[1]))[1]
                if a == 0:
                    continue
                other = ("sum",tuple(sorted(((k,w/a) for k,w in v),key=repr)))
                self.shape[other] = self.shape[v[0][0]]
                new.add(other)
            result.append((mat,other,x,y,a) if left else (other,mat,x,y,a))
        return result, len(new)

    def ranks(self, terms):
        pairs=defaultdict(list)
        for t in terms:
            pairs[t[2],t[3]].append(t)
        ranks=0
        rank_terms=0
        deficient=0
        for ts in pairs.values():
            left={t:i for i,t in enumerate(sorted({t[0] for t in ts},key=repr))}
            right={t:i for i,t in enumerate(sorted({t[1] for t in ts},key=repr))}
            c=np.zeros((len(left),len(right)))
            for l,r,x,y,a in ts:
                c[left[l],right[r]]+=a
            rank=int(np.linalg.matrix_rank(c))
            ranks+=rank
            rank_terms+=len(ts)
            deficient+=rank<min(len(left),len(right))
        return dict(pairs=len(pairs),terms=rank_terms,rank_sum=ranks,rank_deficient_pairs=deficient)

    def mixed(self, terms):
        by_out = defaultdict(list)
        for t in terms:
            by_out[t[3]].append(t)
        total=0
        left=right=0
        for ts in by_out.values():
            # Start with all left and all right, then greedily flip individual
            # terms while charging the first activation of each outer group.
            best=None
            for start in (True,False):
                choices=[start]*len(ts)
                counts=Counter()
                for t in ts:
                    counts[(start,t[1] if start else t[0])]+=1
                while True:
                    gain=0
                    idx=-1
                    for i,(t,b) in enumerate(zip(ts,choices)):
                        old=(b,t[1] if b else t[0])
                        new=(not b,t[0] if b else t[1])
                        fi,fo,_=self.costs(t,b)
                        gi,go,_=self.costs(t,not b)
                        change=fi-gi+(fo if counts[old]==1 else 0)-(go if counts[new]==0 else 0)
                        if change>gain:
                            gain,idx=change,i
                    if idx<0:
                        break
                    b=choices[idx];t=ts[idx]
                    counts[(b,t[1] if b else t[0])]-=1
                    counts[(not b,t[0] if b else t[1])]+=1
                    choices[idx]=not b
                cost=0
                active=set()
                for t,b in zip(ts,choices):
                    fi,fo,_=self.costs(t,b)
                    key=(b,t[1] if b else t[0])
                    cost+=fi+(fo if key not in active else 0)
                    active.add(key)
                if best is None or cost<best[0]:
                    best=cost,sum(choices),len(choices)-sum(choices)
            total+=best[0];left+=best[1];right+=best[2]
        return dict(flops=total,left=left,right=right)

    def exact_mixed(self, terms):
        by_out=defaultdict(list)
        for t in terms:
            by_out[t[3]].append(t)
        total=0
        for ts in by_out.values():
            groups={}
            arcs=[]
            next_vertex=2+len(ts)
            infinity=1<<60
            for idx,t in enumerate(ts,2):
                li,lo,_=self.costs(t,True)
                ri,ro,_=self.costs(t,False)
                arcs.extend([(0,idx,ri),(idx,1,li)])
                for left,mat,outer in ((True,t[1],lo),(False,t[0],ro)):
                    key=(left,mat)
                    if key not in groups:
                        groups[key]=next_vertex
                        next_vertex+=1
                        g=groups[key]
                        arcs.append((g,1,outer) if left else (0,g,outer))
                    g=groups[key]
                    arcs.append((idx,g,infinity) if left else (g,idx,infinity))
            total+=minimum_cut(next_vertex,arcs)
        return total

    def composite_factors(self):
        # A local coefficient block is a complete bipartite graph between
        # its left and right physical/virtual labels. Its connected
        # components are the quantum-number groups used by the SVD.
        parent={}
        dimension={}

        def find(x):
            parent.setdefault(x,x)
            while parent[x]!=x:
                parent[x]=parent[parent[x]]
                x=parent[x]
            return x

        groups={}
        for x,(l,r) in self.labels.items():
            a,b=(0,l),(1,r)
            dimension[a],dimension[b]=self.blocks[x]
            parent[find(b)]=find(a)
        for x,(l,r) in self.labels.items():
            groups[x]=find((0,l))
        pairs=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        for l,r,x,y,a in self.normalized:
            il,ir=self.labels[x]
            ol,orr=self.labels[y]
            pairs[groups[x],groups[y]][(il,ol,l)][(ir,orr,r)].append(a)

        def factor_cost(left,right):
            # Entries are (in label, out label, fixed matrix), with
            # proportional coefficient rows already factored.
            left_edges={(i,o):[] for i,o,_ in left}
            right_edges={(i,o):[] for i,o,_ in right}
            for i,o,m in left:
                left_edges[i,o].append(m)
            for i,o,m in right:
                right_edges[i,o].append(m)
            li={i for i,o in left_edges};lo={o for i,o in left_edges}
            ri={i for i,o in right_edges};ro={o for i,o in right_edges}
            ld=lambda m:(m+3)//4*4
            dim=lambda side,p:dimension[side,p]
            outer_left=sum(ld(dim(0,o)) for o in lo)
            outer_right=sum(dim(1,o) for o in ro)
            inner_left=sum(ld(dim(0,i)) for i in li)
            inner_right=sum(dim(1,i) for i in ri)
            fl=sum(2*ld(dim(0,o))*(1 if all(m in self.identity for m in matrices) else dim(0,i))
                   for (i,o),matrices in left_edges.items())
            fr=sum(2*dim(1,o)*(1 if all(m in self.identity for m in matrices) else dim(1,i))
                   for (i,o),matrices in right_edges.items())
            a=fl*inner_right+fr*outer_left
            b=fr*inner_left+fl*outer_right
            dense_left=sum(dim(0,i) for i in li)
            dense_right=inner_right
            dense_out_left=outer_left
            dense_out_right=outer_right
            da=2*dense_out_left*dense_left*dense_right+2*dense_out_left*dense_right*dense_out_right
            db=2*inner_left*dense_right*dense_out_right+2*dense_out_left*inner_left*dense_out_right
            return min(a,b),min(da,db),min(outer_left*inner_right,inner_left*outer_right)

        def group_rows(rows, swap):
            transverse=defaultdict(list)
            for a,row in rows.items():
                coefficients=[(b,math.fsum(v)) for b,v in row.items()]
                coefficients=[(b,w) for b,w in coefficients if w]
                if not coefficients:
                    continue
                coefficients.sort(key=lambda t:repr(t[0]))
                scale=max(coefficients,key=lambda t:abs(t[1]))[1]
                key=tuple((b,w/scale) for b,w in coefficients)
                transverse[key].append(a)
            sparse=dense=elements=0
            for k,v in transverse.items():
                other=[b for b,_ in k]
                a,b,c=factor_cost(other,v) if swap else factor_cost(v,other)
                sparse+=a;dense+=b;elements+=c
            return sparse,dense,elements,len(transverse)

        sparse=dense=words=factors=0
        for rows in pairs.values():
            cols=defaultdict(lambda:defaultdict(list))
            for a,row in rows.items():
                for b,values in row.items():
                    cols[b][a]=values
            a=group_rows(rows,False);b=group_rows(cols,True)
            s,d,w,n=min(a,b)
            sparse+=s;dense+=d;words+=w;factors+=n
        return dict(sector_pairs=len(pairs),factors=factors,sparse_flops=sparse,
                    dense_flops=dense,intermediate_bytes=8*words)

    def report(self):
        merged,n1=self.combine(self.normalized,True)
        reverse,n2=self.combine(self.normalized,False)
        both,n3=self.combine(merged,False)
        return dict(terms=len(self.terms),normalized_terms=len(self.normalized),
                    current_left=self.stats(self.terms,True),
                    normalized_left=self.stats(self.normalized,True),
                    normalized_right=self.stats(self.normalized,False),
                    mixed=self.mixed(self.normalized),exact_mixed=self.exact_mixed(self.normalized),
                    combine_right=dict(terms=len(merged),new=n1,left=self.stats(merged,True),mixed=self.mixed(merged)),
                    combine_left=dict(terms=len(reverse),new=n2,left=self.stats(reverse,True),mixed=self.mixed(reverse)),
                    combine_both=dict(terms=len(both),new=n1+n3,left=self.stats(both,True),mixed=self.mixed(both),exact_mixed=self.exact_mixed(both)),
                    composite_factors=self.composite_factors(),pair_ranks=self.ranks(self.normalized),
                    merged_pair_ranks=self.ranks(both))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures",nargs="+")
    for path in parser.parse_args().captures:
        print(json.dumps(dict(path=path,**Analysis(path).report()),sort_keys=True))
