#!/usr/bin/env bash
# Compare persistent environment representations using the same actual warm MPS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ $# -lt 9 ]]; then
    echo "usage: benchmark_adjoint_storage.sh RUN WARM CAP MODE LENGTH WIDTH PARTICLES ALGORITHM CORES [full adjoint ...]" >&2
    exit 2
fi
run=$1; warm=$2; cap=$3; symmetry=$4; length=$5; width=$6; particles=$7; algorithm=$8; cores=$9
shift 9
build=${DMRG_BUILD_DIR:-build/native}
count=${DMRG_SWEEPS:-1}
if [[ $# == 0 ]]; then set -- full adjoint; fi
mkdir -p "$run"
if [[ -z "${MKLROOT:-}" ]]; then set +u; source /opt/intel/oneapi/setvars.sh >/dev/null; set -u; fi
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE KMP_BLOCKTIME=0
threads=$(taskset -c "$cores" nproc)
sym=(--mode "$symmetry" --sz 0)
if [[ "$symmetry" == chargesu2 ]]; then sym=(--mode "$symmetry" --twoS 0); fi
python3 - "$warm" "$cap" "$symmetry" "$length" "$width" "$particles" > "$run/input.json" <<'PY'
import json,struct,sys
path,cap,mode,Lx,Ly,N=sys.argv[1:]; cap,Lx,Ly,N=map(int,(cap,Lx,Ly,N))
with open(path,'rb') as f:
    magic,version,L,n,z=struct.unpack('<QIiii',f.read(24))
    assert (magic,version,L,n,z)==(0x3153504d464941,3 if mode=='chargesu2' else 1,Lx*Ly,N,0)
    dims=[]
    for _ in range(L+1):
        count,=struct.unpack('<i',f.read(4));dims.append(sum(struct.unpack('<iii',f.read(12))[2] for _ in range(count)))
assert max(dims)==dims[L//2]==cap
print(json.dumps(dict(cap=cap,dimensions=dims)))
PY
{
    hostname
    date -Is
    sha256sum "$build/dmrg"
} > "$run/machine.txt"
for storage in "$@"; do
    out="$run/$storage"; trial=1
    while [[ -e "$out/result.jsonl" ]]; do trial=$((trial+1)); out="$run/$storage-r$trial"; done
    mkdir -p "$out"
    cmd=(taskset -c "$cores" "$build/dmrg" hubbard --length "$length" --width "$width" --periodic 1 --N "$particles" "${sym[@]}"
        --U 8 --t 1 --cap "$cap" --threads "$threads" --algorithm "$algorithm" --path auto --svd auto --svd-gram-min 1
        --fixed-krylov 5 --fixed-solver auto --local-tol 1e-9 --energy-tol 1e-12 --stable-sweeps "$((count+1))"
        --sweeps "$count" --initial-noise 0 --diagnostics 0 --seed 2026 --memory-profile 1 --compact-environments 1
        --environment-storage "$storage" --import-mps "$warm" --environment-adjoint "${DMRG_ENVIRONMENT_ADJOINT:-auto}"
        --verify-environment "${DMRG_VERIFY_ENVIRONMENT:-0}" --verify-expansion "${DMRG_VERIFY_EXPANSION:-0}")
    printf '%q ' "${cmd[@]}" > "$out/run.command"; printf '\n' >> "$out/run.command"
    /usr/bin/time -v -o "$out/run.time" "${cmd[@]}" > "$out/result.jsonl" 2> "$out/progress.log"
    python3 - "$out/result.jsonl" "$cap" "$count" <<'PY'
import json,math,sys
rows=[json.loads(l) for l in open(sys.argv[1])];cap,count=map(int,sys.argv[2:]);r=[x for x in rows if x['type']=='sweep']
assert rows[-1]['type']=='summary' and len(r)==count and all(x['center_states']==x['max_states']==cap and math.isfinite(x['energy']) for x in r)
for x in r:
    print(json.dumps({k:x[k] for k in ('sweep','seconds','energy','matvec_calls','peak_environment_bytes','peak_rss_bytes','environment_adjoint_seconds','environment_adjoint_blocks')}))
PY
    date -Is > "$out/finished"
done
date -Is > "$run/finished"
