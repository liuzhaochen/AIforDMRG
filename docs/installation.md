# Installation

Builds are tested on Linux x86-64 with AVX2/FMA, Intel oneAPI C++ (`icpx`), oneMKL, OpenMP, a GCC C++ standard library, binutils and Bash. Clone the repository, load the oneAPI environment, and run the build script from the repository root.

```bash
git clone https://github.com/liuzhaochen/AIforDMRG.git
cd AIforDMRG
source /opt/intel/oneapi/setvars.sh
bash scripts/build.sh build/native
```

This produces the `dmrg` executable, `libaifordmrg.a` static library, tests and example programs under `build/native/`. Load the oneAPI environment when compiling or running the programs. Set `ONEAPI_ROOT` to a custom oneAPI installation before running `scripts/build.sh` if needed. The test and benchmark scripts also use Python 3 and Linux utilities such as `taskset`.

Run the independent exact-diagonalization and regression suite on an allocated compute node. The following example assumes at least four allocated logical CPUs.

```bash
DMRG_CPU_LIST=$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status) \
    DMRG_TEST_THREADS=4 bash test/verify.sh
bash test/restart_cli.sh build/native/dmrg runs/restart-check
```

The verification script builds a fresh executable, checks the real and complex solvers and disk-backed environments, and writes the results to `runs/<run-id>/`. Use a new run directory for subsequent restart tests.

## Install the library

Install the library to a local prefix for use in other projects.

```bash
bash scripts/install.sh build/native "$HOME/.local"
```

Use `#include <aifordmrg/aifordmrg.hpp>` with the installed library. In the [custom-model compilation command](getting-started.md#define-your-own-hamiltonian), replace `-Isrc` with `-I"$HOME/.local/include"` and the static-library path with `-L"$HOME/.local/lib" -laifordmrg`.
