#!/usr/bin/env bash
# Execute on the CPU compute node that supplies the selected cores.
set -euo pipefail
benchmark_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$benchmark_dir/../.." && pwd)
cd "$project_dir"
run_id=${1:-compare-$(date -u +%Y%m%dT%H%M%SZ)-$$}
cap=${2:-256}
threads=${3:-8}
sweeps=${4:-2}
case "$run_id" in */*|..|.) echo "Use a simple run ID" >&2; exit 2;; esac
if (( cap<1 || threads<1 || sweeps<1 )); then echo "Invalid cap, threads or sweeps" >&2; exit 2; fi
cpu_list=${DMRG_CPU_LIST:-$(seq -s, 0 $((threads-1)))}
run_dir="runs/$run_id"
build_dir=${DMRG_COMPARE_BUILD:-"build/$run_id"}
if [[ -z "${DMRG_COMPARE_BUILD:-}" ]]; then
    DMRG_CPU_LIST="$cpu_list" DMRG_TEST_THREADS="$threads" "$project_dir/test/verify.sh" "$run_id"
else
    if [[ -e "$run_dir" ]]; then echo "Run ID already exists" >&2; exit 2; fi
    mkdir -p "$run_dir"
fi
mkdir -p "$run_dir/comparison"
if ! command -v icpx >/dev/null 2>&1 || [[ -z "${MKLROOT:-}" ]]; then
    set +u
    source /opt/intel/oneapi/setvars.sh >/dev/null
    set -u
fi
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
{
    hostname
    date -Is
    uptime
    lscpu
    printf 'CPU list: %s\nBuild: %s\n' "$cpu_list" "$build_dir"
    sha256sum "$build_dir/dmrg"
} > "$run_dir/comparison/machine.txt"
capture_sweep=$((sweeps>1 ? 1 : 0))
common=(hubbard --length 8 --width 4 --periodic 1 --N 28 --sz 0 --cap "$cap" --sweeps "$sweeps" --threads "$threads" --blas-threads "$threads" --krylov 40 --local-tol 1e-9 --energy-tol 1e-8 --seed 2026 --capture-sweep "$capture_sweep")
for variant in B C Cpanel; do
    case "$variant" in
      B) extra=(--path B --orthog mgs);;
      C) extra=(--path auto --orthog mgs);;
      Cpanel) extra=(--path auto --orthog auto);;
    esac
    d="$run_dir/comparison/$variant"
    mkdir -p "$d"
    printf '%q ' taskset -c "$cpu_list" "$build_dir/dmrg" "${common[@]}" "${extra[@]}" --capture "$d/center.capture" > "$d/command.txt"
    printf '\n' >> "$d/command.txt"
    taskset -c "$cpu_list" /usr/bin/time -v -o "$d/time.txt" "$build_dir/dmrg" "${common[@]}" "${extra[@]}" --capture "$d/center.capture" > "$d/sweeps.jsonl" 2> "$d/progress.log"
    echo "$variant"
    tail -n 2 "$d/progress.log"
done
if (( cap<=64 )); then reps=180; elif (( cap<=256 )); then reps=30; else reps=10; fi
python3 "$benchmark_dir/bench_replay.py" "$build_dir/dmrg" "$run_dir/comparison/replay.jsonl" \
    --capture "$cap:$reps:$run_dir/comparison/B/center.capture" --trials 3 --cores "$cpu_list" \
    --config "B:$threads:32768" --config "auto:$threads:32768"
echo "Results: $run_dir/comparison"
