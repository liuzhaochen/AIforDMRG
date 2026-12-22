#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
src_dir="$project_dir/src"
build_dir=${1:-"$project_dir/build/native"}
mkdir -p "$build_dir"
if ! command -v icpx >/dev/null 2>&1 || [[ -z "${MKLROOT:-}" ]]; then
    set +u
    source "${ONEAPI_ROOT:-/opt/intel/oneapi}/setvars.sh" >/dev/null
    set -u
fi
compiler=${CXX:-icpx}
flags=(--gcc-toolchain=/usr -std=c++20 -O3 -march=haswell -fp-model=precise -DNDEBUG -qmkl=parallel -qopenmp -Wall -Wextra -Wno-missing-field-initializers)
if [[ "${SANITIZE:-0}" == 1 ]]; then
    flags=(--gcc-toolchain=/usr -std=c++20 -O1 -g -march=haswell -fp-model=precise -qmkl=parallel -qopenmp -fsanitize=address,undefined -fno-omit-frame-pointer)
fi
{
    "$compiler" --version
    printf '%q ' "$compiler" "${flags[@]}"
    printf '\nMKLROOT=%s\n' "$MKLROOT"
} > "$build_dir/build.txt"
"$compiler" "${flags[@]}" -c "$src_dir/model.cpp" -o "$build_dir/model.o"
"$compiler" "${flags[@]}" -c "$src_dir/su2.cpp" -o "$build_dir/su2.o"
"$compiler" "${flags[@]}" -c "$src_dir/solver.cpp" -o "$build_dir/solver.o"
"$compiler" "${flags[@]}" -c "$src_dir/complex.cpp" -o "$build_dir/complex.o"
ar rcs "$build_dir/libaifordmrg.a" "$build_dir/model.o" "$build_dir/su2.o" "$build_dir/solver.o" "$build_dir/complex.o"
"$compiler" "${flags[@]}" -I"$src_dir" "$src_dir/main.cpp" "$build_dir/libaifordmrg.a" -lstdc++fs -o "$build_dir/dmrg"
"$compiler" "${flags[@]}" -I"$src_dir" "$project_dir/test/test.cpp" "$build_dir/libaifordmrg.a" -lstdc++fs -o "$build_dir/test"
"$compiler" "${flags[@]}" -I"$src_dir" "$project_dir/test/complex_test.cpp" "$build_dir/libaifordmrg.a" -lstdc++fs -o "$build_dir/complex_test"
"$compiler" "${flags[@]}" -I"$src_dir" "$project_dir/test/environment_disk_test.cpp" "$build_dir/libaifordmrg.a" -lstdc++fs -o "$build_dir/environment_disk_test"
"$compiler" "${flags[@]}" -I"$src_dir" "$project_dir/example/custom_example.cpp" "$build_dir/libaifordmrg.a" -lstdc++fs -o "$build_dir/custom_example"
"$compiler" "${flags[@]}" -I"$src_dir" "$project_dir/example/initial_state_example.cpp" "$build_dir/libaifordmrg.a" -lstdc++fs -o "$build_dir/initial_state_example"
"$compiler" "${flags[@]}" -I"$src_dir" "$project_dir/example/complex_example.cpp" "$build_dir/libaifordmrg.a" -lstdc++fs -o "$build_dir/complex_example"
"$compiler" "${flags[@]}" -I"$src_dir" "$project_dir/example/research_example.cpp" "$build_dir/libaifordmrg.a" -lstdc++fs -o "$build_dir/research_example"
"$compiler" "${flags[@]}" -I"$src_dir" "$project_dir/example/spin_cylinder_example.cpp" "$build_dir/libaifordmrg.a" -lstdc++fs -o "$build_dir/spin_cylinder"
"$compiler" "${flags[@]}" -I"$src_dir" -qopenmp "$project_dir/benchmark/kernels/calibrate.cpp" -o "$build_dir/calibrate"
