#!/usr/bin/env python3
"""Measure baseline and candidate execution paths on the same captured workload."""
import argparse
import json
from pathlib import Path
import random
import socket
import subprocess
import time

parser=argparse.ArgumentParser()
parser.add_argument("binary")
parser.add_argument("output")
parser.add_argument("--capture",action="append",required=True,help="CAP:REPETITIONS:PATH")
parser.add_argument("--config",action="append",required=True,help="PATH:THREADS:CUTOFF[:TILE_BYTES]")
parser.add_argument("--trials",type=int,default=3)
parser.add_argument("--cores",default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15")
parser.add_argument("--gemm",choices=("direct","packed","packed-all"),default="direct")
parser.add_argument("--cache-ratio",type=int,default=8)
parser.add_argument("--reference",choices=("scalar","blas"),default="scalar")
args=parser.parse_args()
cores=args.cores.split(",")
configs=[(p,int(t),int(c),int(extra[0]) if extra else 2097152) for p,t,c,*extra in (s.split(":") for s in args.config)]
captures=[(int(c),int(r),p) for c,r,p in (s.split(":",2) for s in args.capture)]
rng=random.Random(218)
output=Path(args.output)
output.parent.mkdir(parents=True,exist_ok=True)
with output.open("x") as f:
    for cap,rep,capture in captures:
        for trial in range(args.trials):
            order=configs[:]
            rng.shuffle(order)
            for path,threads,cutoff,tile_bytes in order:
                if threads>len(cores):raise ValueError("insufficient cores in --cores")
                affinity=",".join(cores[:threads])
                cmd=["taskset","-c",affinity,args.binary,"replay",capture,str(rep),str(threads),path,str(cutoff),str(tile_bytes),args.gemm,str(args.cache_ratio),args.reference]
                t=time.perf_counter()
                result=subprocess.run(cmd,check=True,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                row=json.loads(result.stdout)
                row.update(cap=cap,trial=trial,host=socket.gethostname(),affinity=affinity,
                           process_seconds=time.perf_counter()-t,capture=capture,command=cmd)
                line=json.dumps(row,sort_keys=True)
                f.write(line+"\n");f.flush()
                print(f'D={cap} {path} T={threads} cutoff={cutoff} tile={tile_bytes}: {row["seconds"]*1e3/rep:.3f} ms  error={row["random_error"]:.2e}',flush=True)
