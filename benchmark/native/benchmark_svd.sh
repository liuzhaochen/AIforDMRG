#!/usr/bin/env bash
set -euo pipefail
# Measure complete sweeps only after the actual central bond has reached cap.
if [[ $# -lt 6 ]]; then
    echo "usage: benchmark_svd.sh RUN_DIR WARM_MPS CAP CORES SWEEPS MODE[:THREADS[:GRAM_MIN]] ..." >&2
    exit 2
fi
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$project"
run=$1; warm=$2; cap=$3; cores=$4; sweeps=$5
shift 5
build=${SVD_BUILD_DIR:-build/native}
symmetry=${DMRG_MODE:-chargesz}
if [[ "$symmetry" != chargesz && "$symmetry" != chargesu2 ]]; then
    echo "DMRG_MODE must be chargesz or chargesu2" >&2
    exit 2
fi
mkdir -p "$run"
if [[ -z "${MKLROOT:-}" ]] || ! command -v icpx >/dev/null 2>&1; then
    set +u
    source /opt/intel/oneapi/setvars.sh >/dev/null
    set -u
fi
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
threads=$(taskset -c "$cores" nproc)
python3 - "$warm" "$cap" "$symmetry" <<'PY' > "$run/start-dimensions.txt"
import struct
import sys
with open(sys.argv[1], "rb") as f:
    magic, version, L, N, z = struct.unpack("<QIiii", f.read(24))
    reduced = sys.argv[3] == "chargesu2"
    assert magic == 0x3153504d464941 and version == (3 if reduced else 1) and (L, N, z) == (32, 28, 0)
    dims = []
    full_dims = []
    for i in range(L+1):
        count, = struct.unpack("<i", f.read(4))
        sectors = [struct.unpack("<iii", f.read(12)) for _ in range(count)]
        dims.append(sum(s[2] for s in sectors))
        full_dims.append(sum((s[1]+1)*s[2] for s in sectors) if reduced else dims[-1])
    cap = int(sys.argv[2])
    assert max(dims) == dims[L//2] == cap, (cap, dims)
    print("full bonds:", dims.count(cap), "dimensions:", dims)
    print("cap unit:", "multiplets" if reduced else "states", "full dimensions:", full_dims)
PY
{
    hostname
    date -Is
    uptime
    lscpu
    sha256sum "$warm" "$build/dmrg"
} > "$run/machine.txt"
for config in "$@"; do
    IFS=: read -r mode nt gram_min <<< "$config"
    nt=${nt:-0}; gram_min=${gram_min:-12}
    stem="$run/$mode-t${nt}-g${gram_min}${RUN_SUFFIX:-}"
    log="$stem"
    trial=1
    while [[ -e "$log.jsonl" ]]; do
        trial=$((trial+1))
        log="$stem-r$trial"
    done
    target=(--mode "$symmetry" --sz 0)
    if [[ "$symmetry" == chargesu2 ]]; then target=(--mode "$symmetry" --twoS 0); fi
    cmd=("$build/dmrg" hubbard --length 8 --width 4 --periodic 1 --N 28 "${target[@]}" --cap "$cap"
        --sweeps "$sweeps" --threads "$threads" --path "${DMRG_PATH:-auto}" --blas-threads "${DMRG_BLAS_THREADS:-0}" --fixed-krylov 5 --fixed-solver "${DMRG_FIXED_SOLVER:-auto}" --initial-noise 0 --local-tol 1e-9
        --energy-tol 1e-12 --stable-sweeps "$((sweeps+1))" --diagnostics "${DIAGNOSTICS:-0}"
        --import-mps "$warm" --svd "$mode" --svd-threads "$nt" --svd-inner "${DMRG_SVD_INNER:-1}" --svd-gram-min "$gram_min"
        --environment "${DMRG_ENVIRONMENT:-auto}" --environment-threads "${DMRG_ENV_THREADS:-0}"
        --plan-builder "${DMRG_PLAN_BUILDER:-auto}" --verify-environment "${DMRG_VERIFY_ENVIRONMENT:-0}")
    if [[ -n "${DMRG_ALGORITHM:-}" ]]; then cmd+=(--algorithm "$DMRG_ALGORITHM"); fi
    if [[ -n "${DMRG_ENVIRONMENT_ADJOINT:-}" ]]; then cmd+=(--environment-adjoint "$DMRG_ENVIRONMENT_ADJOINT"); fi
    if [[ -n "${DMRG_ONE_SITE_HALF:-}" ]]; then cmd+=(--one-site-half "$DMRG_ONE_SITE_HALF"); fi
    if [[ -n "${DMRG_ONE_SITE_SPLIT:-}" ]]; then cmd+=(--one-site-split "$DMRG_ONE_SITE_SPLIT"); fi
    if [[ -n "${DMRG_HALF_ENVIRONMENT:-}" ]]; then cmd+=(--half-environment "$DMRG_HALF_ENVIRONMENT"); fi
    if [[ -n "${DMRG_ENVIRONMENT_STRIPES:-}" ]]; then cmd+=(--environment-stripes "$DMRG_ENVIRONMENT_STRIPES"); fi
    if [[ -n "${DMRG_ONE_SITE_CACHE:-}" ]]; then cmd+=(--one-site-cache "$DMRG_ONE_SITE_CACHE"); fi
    if [[ -n "${DMRG_ONE_SITE_LAYOUT:-}" ]]; then cmd+=(--one-site-layout "$DMRG_ONE_SITE_LAYOUT"); fi
    if [[ -n "${DMRG_EXPANSION_FRACTION:-}" ]]; then cmd+=(--expansion-fraction "$DMRG_EXPANSION_FRACTION"); fi
    if [[ -n "${DMRG_EXPANSION_ALPHA:-}" ]]; then cmd+=(--expansion-alpha "$DMRG_EXPANSION_ALPHA"); fi
    if [[ -n "${DMRG_EXPANSION_CUTOFF:-}" ]]; then cmd+=(--expansion-cutoff "$DMRG_EXPANSION_CUTOFF"); fi
    if [[ -n "${DMRG_EXPANSION_QR:-}" ]]; then cmd+=(--expansion-qr "$DMRG_EXPANSION_QR"); fi
    if [[ -n "${DMRG_EXPANSION_SAMPLING:-}" ]]; then cmd+=(--expansion-sampling "$DMRG_EXPANSION_SAMPLING"); fi
    if [[ -n "${DMRG_EXPANSION_RANDOM:-}" ]]; then cmd+=(--expansion-random "$DMRG_EXPANSION_RANDOM"); fi
    if [[ -n "${DMRG_VERIFY_EXPANSION:-}" ]]; then cmd+=(--verify-expansion "$DMRG_VERIFY_EXPANSION"); fi
    if [[ -n "${DMRG_GEMM:-}" ]]; then cmd+=(--gemm "$DMRG_GEMM"); fi
    if [[ -n "${DMRG_SU2_MPO:-}" ]]; then cmd+=(--su2-mpo "$DMRG_SU2_MPO"); fi
    if [[ -n "${DMRG_SU2_FUSION:-}" ]]; then cmd+=(--su2-fusion "$DMRG_SU2_FUSION"); fi
    if [[ -n "${DMRG_PACK_RATIO:-}" ]]; then cmd+=(--gemm-pack-ratio "$DMRG_PACK_RATIO"); fi
    if [[ -n "${DMRG_CACHE_RATIO:-}" ]]; then cmd+=(--cache-ratio "$DMRG_CACHE_RATIO"); fi
    if [[ -n "${DMRG_MICRO_CUTOFF:-}" ]]; then cmd+=(--micro-cutoff "$DMRG_MICRO_CUTOFF"); fi
    if [[ -n "${DMRG_SVD_BACK_INNER:-}" ]]; then cmd+=(--svd-back-inner "$DMRG_SVD_BACK_INNER"); fi
    if [[ -n "${DMRG_SVD_SCHEDULE:-}" ]]; then cmd+=(--svd-schedule "$DMRG_SVD_SCHEDULE"); fi
    if [[ "$mode" == itensor ]]; then
        if [[ "$symmetry" != chargesz ]]; then echo "ITensor benchmark requires a ChargeSz checkpoint" >&2; exit 2; fi
        cmd=("${ITENSOR_BUILD_DIR:-build/itensor-benchmark-v320}/dmrg" "$warm" 8 4 1 28 0
            "$cap" "$sweeps" 4 "$threads" 1 1e-12 1e-9)
    elif [[ "${SVD_TRACE:-0}" == 1 ]]; then
        cmd+=(--svd-trace "$log.csv")
    fi
    printf '%q ' taskset -c "$cores" "${cmd[@]}" > "$log.command"
    printf '\n' >> "$log.command"
    /usr/bin/time -v -o "$log.time" taskset -c "$cores" "${cmd[@]}" > "$log.jsonl" 2> "$log.stderr"
    python3 - "$log.jsonl" "$cap" "$sweeps" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    rows = [json.loads(l) for l in f if l.startswith("{")]
sweeps = [r for r in rows if r["type"] == "sweep"]
cap, count = map(int, sys.argv[2:])
assert rows[-1]["type"] == "summary" and len(sweeps) == count
assert all(r["max_states"] == r["center_states"] == cap for r in sweeps), sweeps
print(sys.argv[1], "seconds", sum(r["seconds"] for r in sweeps),
      "SVD seconds", sum(r["svd_seconds"] for r in sweeps) if "svd_seconds" in sweeps[0] else None,
      "energy", sweeps[-1]["energy"], "full bonds", sweeps[-1]["full_bonds"])
PY
done
