#!/usr/bin/env bash
# Execute on a CPU compute node with the selected CPU allocation.
set -euo pipefail
project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
run_id=${1:-phase1-$(date -u +%Y%m%dT%H%M%SZ)-$$}
case "$run_id" in */*|..|.) echo "Use a simple run ID" >&2; exit 2;; esac
run_dir="$project_dir/runs/$run_id"
build_dir="$project_dir/build/$run_id"
if [[ -e "$run_dir" || -e "$build_dir" ]]; then
    echo "Run ID already exists: $run_id" >&2
    exit 2
fi
mkdir -p "$run_dir" "$build_dir"
cpu_list=${DMRG_CPU_LIST:-0}
if ! command -v icpx >/dev/null 2>&1 || [[ -z "${MKLROOT:-}" ]]; then
    set +u
    source /opt/intel/oneapi/setvars.sh >/dev/null
    set -u
fi
{
    date -Is
    hostname
    uptime
    lscpu
    grep Cpus_allowed_list /proc/self/status
    free -h
    printf 'Test CPU list: %s\n' "$cpu_list"
    printf 'MKLROOT=%s\n' "$MKLROOT"
    icpx --version
} > "$run_dir/machine.txt"
(cd "$project_dir" && find src benchmark test example scripts -type f -print0 | sort -z | xargs -0 sha256sum) > "$run_dir/source.sha256"
taskset -c "$cpu_list" "$project_dir/scripts/build.sh" "$build_dir" 2>&1 | tee "$run_dir/build.log"
cp "$build_dir/build.txt" "$run_dir/compiler.txt"
ldd "$build_dir/test" > "$run_dir/linkage.txt"
export MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if taskset -c "$cpu_list" /usr/bin/time -v -o "$run_dir/time.txt" "$build_dir/test" "$run_dir" 2>"$run_dir/stderr.log" | tee "$run_dir/tests.jsonl"; then
    test_threads=${DMRG_TEST_THREADS:-1}
    if taskset -c "$cpu_list" "$build_dir/test" "$run_dir/auto" auto "$test_threads" 32768 0 auto > "$run_dir/optimized-tests.jsonl" 2>"$run_dir/optimized-stderr.log" &&
        taskset -c "$cpu_list" "$build_dir/test" "$run_dir/identity" identity-mixed-dynamic "$test_threads" 32768 "$test_threads" row-avx 2097152 auto-dc 1 auto linear projected 1 packed 2 > "$run_dir/identity-tests.jsonl" 2>"$run_dir/identity-stderr.log" &&
        taskset -c "$cpu_list" "$build_dir/test" "$run_dir/reduced" identity-mixed-input-cache "$test_threads" 32768 "$test_threads" row-avx 2097152 auto-dc 1 fused linear projected 1 packed 2 rank pair > "$run_dir/reduced-tests.jsonl" 2>"$run_dir/reduced-stderr.log" &&
        taskset -c "$cpu_list" "$build_dir/custom_example" > "$run_dir/custom_example.txt" &&
        taskset -c "$cpu_list" "$build_dir/complex_test" "$run_dir/complex" "$test_threads" > "$run_dir/complex-tests.log" 2> "$run_dir/complex-stderr.log" &&
        taskset -c "$cpu_list" "$build_dir/environment_disk_test" "$run_dir/environment-disk" "$test_threads" > "$run_dir/environment-disk-tests.log" 2> "$run_dir/environment-disk-stderr.log"; then
        printf 'PASS\n' > "$run_dir/status"
    else
        printf 'FAIL optimized test or example\n' > "$run_dir/status"
        cat "$run_dir/optimized-stderr.log" >&2
        if [[ -f "$run_dir/identity-stderr.log" ]]; then cat "$run_dir/identity-stderr.log" >&2; fi
        if [[ -f "$run_dir/reduced-stderr.log" ]]; then cat "$run_dir/reduced-stderr.log" >&2; fi
        if [[ -f "$run_dir/complex-stderr.log" ]]; then cat "$run_dir/complex-stderr.log" >&2; fi
        if [[ -f "$run_dir/environment-disk-stderr.log" ]]; then cat "$run_dir/environment-disk-stderr.log" >&2; fi
        exit 1
    fi
else
    printf 'FAIL\n' > "$run_dir/status"
    cat "$run_dir/stderr.log" >&2
    exit 1
fi
printf 'Results: %s\n' "$run_dir"
