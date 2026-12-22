#!/usr/bin/env bash
set -euo pipefail
# Invoke on a compute node using the selected CPU allocation.
# Run the native solver first to generate the common initial MPS.
if [[ $# != 12 ]]; then
    echo "usage: run.sh RUN_DIR own|itensor LX LY N twoSz cap sweeps cores niter omp_threads mkl_threads" >&2
    exit 2
fi
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$project"
run=$1; solver=$2; lx=$3; ly=$4; N=$5; sz=$6; cap=$7; sweeps=$8
cores=$9; niter=${10}; omp=${11}; mkl=${12}
if [[ -z "${MKLROOT:-}" ]] || ! command -v icpx >/dev/null 2>&1; then
    set +u
    source /opt/intel/oneapi/setvars.sh >/dev/null
    set -u
fi
mkdir -p "$run"
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
export OMP_NUM_THREADS="$omp" MKL_NUM_THREADS="$mkl"
threads=$(taskset -c "$cores" nproc)
if [[ "$solver" == own ]]; then
    log="$run/own${RUN_SUFFIX:-}"
    cmd=("$project/build/${NATIVE_BUILD:-native}/dmrg" hubbard --length "$lx" --width "$ly" --periodic 1
        --N "$N" --sz "$sz" --cap "$cap" --sweeps "$sweeps" --threads "$threads"
        --local-tol "${LOCAL_TOL:-1e-9}" --energy-tol "${ENERGY_TOL:-1e-6}" --initial-noise 0 --seed 2026
        --export-mps "$run/initial${RUN_SUFFIX:-}.mps")
    if [[ -n "${FIXED_KRYLOV:-}" ]]; then
        cmd+=(--fixed-krylov "$FIXED_KRYLOV" --diagnostics 0)
    fi
elif [[ "$solver" == itensor ]]; then
    log="$run/itensor-n${niter}-o${omp}-m${mkl}${RUN_SUFFIX:-}"
    cmd=("$project/build/itensor-benchmark-v320/dmrg" "$run/initial.mps" "$lx" "$ly" 1 "$N" "$sz" "$cap" "$sweeps"
        "$niter" "$omp" "$mkl" "${ENERGY_TOL:-1e-6}" 1e-9)
else
    echo "unknown solver $solver" >&2
    exit 2
fi
{
    hostname
    date --iso-8601=seconds
    uptime
    free -h
    printf '%q ' taskset -c "$cores" "${cmd[@]}"
    printf '\n'
} > "$log.meta"
/usr/bin/time -v -o "$log.time" taskset -c "$cores" "${cmd[@]}" > "$log.jsonl" 2> "$log.stderr"
