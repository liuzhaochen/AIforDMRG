#!/usr/bin/env bash
# One complete fixed-work sweep at an already mature SU(2) cap, with a
# deliberate time-limit interruption and an exact continuation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ $# != 8 ]]; then
    echo "usage: benchmark_large_cap.sh OUT INPUT_MPS LENGTH WIDTH N CAP CORES BUILD_DIR" >&2
    exit 2
fi
out=$1; input=$2; length=$3; width=$4; particles=$5; cap=$6; cores=$7; build=$8
mkdir -p "$out"
if [[ -z "${MKLROOT:-}" ]]; then set +u; source /opt/intel/oneapi/setvars.sh >/dev/null; set -u; fi
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE KMP_BLOCKTIME=0
threads=$(taskset -c "$cores" nproc)
python3 - "$input" "$length" "$width" "$particles" "$cap" > "$out/input-dimensions.json" <<'PY'
import json,struct,sys
path=sys.argv[1]; Lx,Ly,N,cap=map(int,sys.argv[2:])
with open(path,'rb') as f:
    magic,version,L,n,z=struct.unpack('<QIiii',f.read(24))
    assert (magic,version,L,n,z)==(0x3153504d464941,3,Lx*Ly,N,0)
    dims=[]; full=[]
    for _ in range(L+1):
        count,=struct.unpack('<i',f.read(4)); b=[struct.unpack('<iii',f.read(12)) for _ in range(count)]
        dims.append(sum(d for _,_,d in b)); full.append(sum((j+1)*d for _,j,d in b))
assert max(dims)==dims[L//2]==cap, dims
print(json.dumps(dict(cap=cap,dimensions=dims,full_dimensions=full)))
PY
sha256sum "$build/dmrg" > "$out/binary.sha256"
checkpoint="$out/state.restart"
cmd=(taskset -c "$cores" bash scripts/run_resumable.sh "$checkpoint" "$out/attempts" "$build/dmrg"
     hubbard --length "$length" --width "$width" --periodic 1 --N "$particles" --mode chargesu2 --twoS 0 --U 8 --t 1
     --cap "$cap" --threads "$threads" --algorithm two-site --path auto --svd auto --svd-gram-min 1
     --fixed-krylov 5 --fixed-solver auto --local-tol 1e-9 --energy-tol 1e-12 --diagnostics 0 --seed 2026
     --sweeps 1 --stable-sweeps 2 --initial-noise 0 --memory-profile 1 --compact-environments 1
     --import-mps "$input" --export-mps "$out/final.mps" --export-sweep 1)
if [[ ! -s "$checkpoint" ]]; then
    set +e
    "${cmd[@]}" --time-limit-seconds "${DMRG_TEST_STOP_SECONDS:-600}"
    status=$?
    set -e
    [[ "$status" == 75 || "$status" == 0 ]] || exit "$status"
fi
if [[ ! -s "$out/final.mps" ]]; then "${cmd[@]}"; fi
python3 - "$out" "$cap" "$length" "$width" <<'PY'
import json,math,pathlib,sys
out=pathlib.Path(sys.argv[1]); cap,Lx,Ly=map(int,sys.argv[2:])
attempts=sorted((out/'attempts').glob('attempt.*'),key=lambda a:a.stat().st_mtime_ns)
rows=[]
for path in attempts:
    data=[json.loads(line) for line in (path/'result.jsonl').read_text().splitlines() if line.startswith('{')]
    rows.extend(data)
sweeps=[r for r in rows if r['type']=='sweep']
assert len(sweeps)==1 and rows[-1]['type']=='summary' and not rows[-1]['stopped']
r=sweeps[0]
assert r['center_states']==r['max_states']==cap and r['matvec_calls']==2*(Lx*Ly-1)*5+1
assert math.isfinite(r['energy']) and math.isfinite(r['norm_error']) and abs(r['norm_error'])<1e-9
assert rows[-1]['completed_sweeps']==1 and rows[-1]['center']==0
record=dict(verified=True,interrupted=any(r.get('stopped',False) for r in rows),attempts=len(attempts),sweep=r)
(out/'verified-result.json').write_text(json.dumps(record)+'\n')
print(json.dumps(record))
PY
date -Is > "$out/finished"
