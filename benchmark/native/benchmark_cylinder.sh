#!/usr/bin/env bash
# Warm a Hubbard cylinder to real target dimensions, then measure consecutive sweeps.
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$project"
if [[ $# != 6 ]]; then
    echo "usage: benchmark_cylinder.sh RUN_DIR chargesz|chargesu2 LENGTH WIDTH PARTICLES CORES" >&2
    exit 2
fi
run=$1; symmetry=$2; length=$3; width=$4; particles=$5; cores=$6
if [[ "$symmetry" != chargesz && "$symmetry" != chargesu2 ]]; then
    echo "invalid symmetry" >&2; exit 2
fi
mkdir -p "$run"
exec 9>"$run/queue.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$run/queue.pid"
build=${DMRG_BUILD_DIR:-build/native}
if [[ -z "${MKLROOT:-}" ]] || ! command -v icpx >/dev/null 2>&1; then
    set +u
    source /opt/intel/oneapi/setvars.sh >/dev/null
    set -u
fi
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
threads=$(taskset -c "$cores" nproc)
sym=(--mode "$symmetry" --sz 0)
if [[ "$symmetry" == chargesu2 ]]; then sym=(--mode "$symmetry" --twoS 0); fi
common=("$build/dmrg" hubbard --length "$length" --width "$width" --periodic 1 --N "$particles" "${sym[@]}"
        --U 8 --t 1 --threads "$threads" --algorithm two-site --path auto --svd auto --svd-gram-min 1
        --fixed-krylov 5 --fixed-solver auto --local-tol 1e-9 --energy-tol 1e-12 --diagnostics 0 --seed 2026)
{
    hostname
    date -Is
    uptime
    lscpu
    sha256sum "$build/dmrg"
    printf 'length=%s width=%s N=%s periodic_y=1 mode=%s cores=%s\n' "$length" "$width" "$particles" "$symmetry" "$cores"
} > "$run/machine.txt"

checkpoint_dimensions() {
    python3 - "$1" "$2" "$symmetry" "$length" "$width" "$particles" <<'PY'
import json,struct,sys
path,cap,mode,length,width,particles=sys.argv[1:]
cap,length,width,particles=map(int,(cap,length,width,particles))
with open(path,'rb') as f:
    magic,version,L,N,z=struct.unpack('<QIiii',f.read(24))
    reduced=mode=='chargesu2'
    assert magic==0x3153504d464941 and version==(3 if reduced else 1)
    assert (L,N,z)==(length*width,particles,0)
    dims=[]; full=[]
    for _ in range(L+1):
        n,=struct.unpack('<i',f.read(4))
        b=[struct.unpack('<iii',f.read(12)) for _ in range(n)]
        dims.append(sum(x[2] for x in b))
        full.append(sum(x[2]*(x[1]+1) for x in b) if reduced else dims[-1])
    print(json.dumps(dict(path=path, cap=cap, center=dims[L//2], max=max(dims),
          center_full=full[L//2],max_full=max(full),full_bonds=dims.count(cap),dimensions=dims,full_dimensions=full)))
    if max(dims)!=cap or dims[L//2]!=cap: sys.exit(1)
PY
}

# Every stage leaves its checkpoint, exact command and timing in a unique directory.
run_stage() {
    local name=$1 cap=$2 count=$3 input=$4 noise=$5
    local out="$run/$name" attempt=1
    mkdir -p "$out"
    while [[ -e "$out/result.jsonl" ]]; do
        if [[ -s "$out/state.mps" ]] && python3 - "$out/result.jsonl" "$count" <<'PY'
import sys,json
try:
    rows=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
    assert rows[-1]['type']=='summary' and sum(r['type']=='sweep' for r in rows)==int(sys.argv[2])
except (OSError,ValueError,AssertionError,IndexError,KeyError): sys.exit(1)
PY
        then
            stage_checkpoint="$out/state.mps"
            stage_directory="$out"
            printf '%s already complete %s\n' "$(date -Is)" "$out"
            return
        fi
        attempt=$((attempt+1)); out="$run/$name-r$attempt"; mkdir -p "$out"
    done
    local cmd=("${common[@]}" --cap "$cap" --sweeps "$count" --stable-sweeps "$((count+1))"
               --initial-noise "$noise" --export-mps "$out/state.mps" --export-sweep "$count")
    if [[ -n "$input" ]]; then
        cmd+=(--import-mps "$input")
        sha256sum "$input" > "$out/input.sha256"
    fi
    printf '%q ' taskset -c "$cores" "${cmd[@]}" > "$out/run.command"
    printf '\n' >> "$out/run.command"
    printf '%s starting %s cap=%s sweeps=%s\n' "$(date -Is)" "$out" "$cap" "$count"
    /usr/bin/time -v -o "$out/run.time" taskset -c "$cores" "${cmd[@]}" > "$out/result.jsonl" 2> "$out/progress.log"
    stage_checkpoint="$out/state.mps"
    stage_directory="$out"
    printf '%s complete %s\n' "$(date -Is)" "$out"
    tail -n 1 "$out/progress.log"
}

warm_to_cap() {
    local cap=$1 input=$2 count=$3 extra=0
    run_stage "D${cap}-warm" "$cap" "$count" "$input" 0
    until checkpoint_dimensions "$stage_checkpoint" "$cap" > "$stage_directory/dimensions.json"; do
        extra=$((extra+1))
        if [[ "$extra" -gt 3 ]]; then
            echo "Target $cap did not reach actual central and maximum bond dimensions" >&2
            cat "$stage_directory/dimensions.json" >&2
            return 1
        fi
        run_stage "D${cap}-warm-more${extra}" "$cap" 2 "$stage_checkpoint" 0
    done
    printf '%s actual warm cap verified %s\n' "$(date -Is)" "$stage_checkpoint"
}

measure_cap() {
    local cap=$1 input=$2
    checkpoint_dimensions "$input" "$cap" > "$run/D${cap}-initial-dimensions.json"
    run_stage "D${cap}-measure" "$cap" 3 "$input" 0
    checkpoint_dimensions "$stage_checkpoint" "$cap" > "$stage_directory/dimensions.json"
    python3 - "$stage_directory/result.jsonl" "$cap" <<'PY'
import json,sys,math,statistics
rows=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
sweeps=[r for r in rows if r['type']=='sweep']; cap=int(sys.argv[2])
assert len(sweeps)==3 and all(r['center_states']==r['max_states']==cap and math.isfinite(r['energy']) for r in sweeps)
print(json.dumps(dict(cap=cap,times=[r['seconds'] for r in sweeps],median=statistics.median(r['seconds'] for r in sweeps),
      energies=[r['energy'] for r in sweeps],matvec_calls=[r['matvec_calls'] for r in sweeps],
      center_full_dimension=sweeps[-1]['center_full_dimension'],mpo_dimensions=rows[-1]['mpo_dimensions'])))
PY
}

# Start with a moderate random MPS to obtain a meaningful warm state before increasing cap.
run_stage D1024-warm 1024 6 "" 1e-4
warm_to_cap 2048 "$stage_checkpoint" 3
measure_cap 2048 "$stage_checkpoint"
warm_to_cap 4096 "$stage_checkpoint" 3
measure_cap 4096 "$stage_checkpoint"
printf '%s finished %s\n' "$(date -Is)" "$symmetry" | tee "$run/finished"
