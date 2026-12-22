#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
vendor="$project/external/itensor-cpp-v3.2.0"
build="$project/build/${ITENSOR_BENCH_BUILD:-itensor-benchmark-v320}"
if [[ -z "${MKLROOT:-}" ]] || ! command -v icpx >/dev/null 2>&1; then
    set +u
    source /opt/intel/oneapi/setvars.sh >/dev/null
    set -u
fi
mkdir -p "$build" "$project/external"
if [[ ! -d "$vendor/.git" ]]; then
    git clone --depth 1 --branch v3.2.0 https://github.com/ITensor/ITensor.git "$vendor"
fi
cd "$vendor"
test "$(git rev-parse HEAD)" = 06c04b834cca2fe6af3f68771a3d3fbd791b69d5
python3 - <<'PY'
from pathlib import Path
import re
s = Path("options.mk.sample").read_text()
values = {
    "CCCOM": "icpx --gcc-toolchain=/usr -m64 -std=c++17 -fPIC",
    "PLATFORM": "mkl",
    "BLAS_LAPACK_LIBFLAGS": "-qmkl=parallel",
    "OPTIMIZATIONS": "-O3 -march=haswell -fp-model=precise -DNDEBUG -Wno-unknown-pragmas",
}
for key, value in values.items():
    s = re.sub(r"^" + key + r"\s*=.*$", key + "=" + value, s, flags=re.M)
s = s.replace("#ITENSOR_USE_OMP=1", "ITENSOR_USE_OMP=1")
s += "\nBLAS_LAPACK_INCLUDEFLAGS=-I$(MKLROOT)/include\n"
path = Path("options.mk")
if not path.exists() or path.read_text() != s:
    path.write_text(s)
PY
mkdir -p lib
make configure
make -C itensor -j "${BUILD_JOBS:-6}" build
cp options.mk "$build/options.mk"
git rev-parse HEAD > "$build/commit.txt"
icpx --version > "$build/compiler.txt"
icpx --gcc-toolchain=/usr -std=c++17 -O3 -march=haswell -fp-model=precise -DNDEBUG \
    -DITENSOR_USE_OMP -I"$vendor" -I"$MKLROOT/include" -qopenmp -qmkl=parallel \
    "$project/benchmark/itensor/main.cpp" "$vendor/lib/libitensor.a" -lstdc++fs -o "$build/dmrg"
