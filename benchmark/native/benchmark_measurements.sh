#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ $# != 8 ]]; then echo "usage: benchmark_measurements.sh RUN WARM CAP MODE LENGTH WIDTH PARTICLES CORES" >&2; exit 2; fi
run=$1; warm=$2; cap=$3; mode=$4; length=$5; width=$6; particles=$7; cores=$8
mkdir -p "$run"
build=${DMRG_BUILD_DIR:-build/native}
if [[ -z "${MKLROOT:-}" ]]; then set +u; source /opt/intel/oneapi/setvars.sh >/dev/null; set -u; fi
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE KMP_BLOCKTIME=0
threads=$(taskset -c "$cores" nproc)
sym=(--mode "$mode" --sz 0); if [[ "$mode" == chargesu2 ]]; then sym=(--mode "$mode" --twoS 0); fi
for share in 0 1; do
    out="$run/share$share"; mkdir -p "$out"
    cmd=(taskset -c "$cores" "$build/dmrg" hubbard --length "$length" --width "$width" --periodic 1 --N "$particles" "${sym[@]}" --U 8 --t 1 --cap "$cap" --threads "$threads" --import-mps "$warm" --measure-only 1 --measurement-prefix-sharing "$share")
    printf '%q ' "${cmd[@]}" > "$out/run.command"; printf '\n' >> "$out/run.command"
    /usr/bin/time -v -o "$out/run.time" "${cmd[@]}" > "$out/result.jsonl" 2> "$out/progress.log"
done
python3 - "$run" "$cap" "$particles" <<'PY'
import json,math,sys
from pathlib import Path
run,cap,particles=Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
rows=[[json.loads(line) for line in (run/f'share{s}/result.jsonl').open()] for s in (0,1)]
for r in rows:
    assert r[-1]['type']=='summary' and max(b['dimension'] for b in r[-1]['bonds'])==r[-1]['bonds'][len(r[-1]['bonds'])//2]['dimension']==cap
obs=[[x for x in r if x['type']=='observable'] for r in rows]
assert len(obs[0])==len(obs[1])>0
assert all(abs(sum(x['density'] for x in group)-particles)<1e-8 for group in obs)
error=max(abs(a[k]-b[k]) for a,b in zip(*obs) for k in a if k not in ('type','site','anchor'))
assert math.isfinite(error) and error<1e-10
profiles=[next(x for x in r if x['type']=='measurement_profile') for r in rows]
assert profiles[0]['operator_transfers']==profiles[1]['operator_transfers']+profiles[1]['shared_transfers']
result=dict(cap=cap,error=error,independent=profiles[0],shared=profiles[1]);print(json.dumps(result));(run/'verified.json').write_text(json.dumps(result)+'\n')
PY
