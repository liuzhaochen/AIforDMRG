# AIforDMRG

**AIforDMRG (AI for Density Matrix Renormalization Group)** is a scientific computing library built from scratch by AI agents under human scientific direction.

## Why AIforDMRG?

The project began with the following prompt to an AI agent.

> You are responsible for the physics, implementation and performance experiments. Build and run a complete DMRG solver from scratch. Optimize for the shortest verified time to a converged ground state on the available CPU. Give **zero weight to human readability of the performance-critical code**. Deliver working code, tests, raw timings and a reproducible winning executable or build recipe.

AIforDMRG has two goals.

1. **Build the fastest general-purpose single-node CPU DMRG library for scientific research**, pushing toward the performance limits of the hardware.
2. **Establish a way for AI to autonomously develop, validate, optimize and maintain scientific software.** Human researchers define the scientific objectives and numerical acceptance criteria. AI agents take responsibility for the implementation, experimentation and optimization.

The experiment explores what becomes possible when AI has complete freedom over the implementation and can systematically evaluate algorithms and low-level optimizations without the constraints of human code readability.

The original design principles guide development.

- **Unrestricted implementation.** AI has 100% freedom over the internal representations of MPS and MPO, symmetry reduction, contraction strategies, local eigensolvers, truncation, memory layout and parallel execution. It can replace vendor math-library kernels, fuse operations across library boundaries, and use SIMD intrinsics, compiler IR, assembly or even machine code. The many-body solver is implemented independently from scratch.
- **Verified physics and measured performance.** Independent exact-diagonalization tests establish physical and numerical correctness. A strong native baseline, optimized execution paths and external DMRG libraries provide comparison points. The objective is the shortest end-to-end time to a specified physical accuracy in double precision. Actual sweep timings, memory use, CPU throughput and bandwidth guide optimization toward the machine's limits.
- **General scientific use.** A compact, readable `OpSum`-style C++ interface accepts custom Hamiltonians on arbitrary graphs with ordered local operator products. Compatible symmetry representations share the same model definition. The solver must support new physical models without changes to its internals.

The implementation may be highly specialized. The evidence for its correctness and speed must be easy to verify.

## Library capabilities

The solver is native C++20 and supports five symmetry modes for spin and electron models, including genuine reduced non-Abelian SU(2), FP64 and Complex128 arithmetic, two-site DMRG, single-site RSVD post-expansion, and asynchronous disk-backed environments. Hamiltonians are defined with `OpSum` or `ComplexOpSum`, with automatic fermionic signs and selection of contraction and decomposition strategies.

[Documentation](https://liuzhaochen.github.io/AIforDMRG/) · [Performance comparisons](benchmark/RESULTS.md) · [Examples](example/) · [License](LICENSE)

## Preliminary performance measurements

Representative timings for the 8×4 Hubbard cylinder at filling 7/8 and U/t = 8, using 16 physical cores on a dual-socket Intel Xeon E5-2667 v3 node. Within each row, all libraries start from the same warm MPS at the actual target bond dimension. Timings are seconds per complete two-site sweep, with a local Krylov dimension of at most five.

| Model / cylinder | Symmetry | Cap | Sweeps | AIforDMRG | ITensor C++ | ITensorMPS.jl | Block2 | MPSKit | DMRGKit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubbard 8×4 | ChargeSz | 1024 | 3 | 3.613 | 28.569 | 119.002 | 22.833 | 74.203 | 49.889 |
| Hubbard 8×4 | ChargeSz | 2048 | 3 | 14.840 | 117.021 | 391.753 | 124.360 | 250.695 | — |
| Hubbard 8×4 | ChargeSz | 4096 | 1 | 81.304 | 582.135 | 1410.026 | 558.249 | 1153.20 | — |
| Hubbard 8×4 | ChargeSU2 | 1024 | 3 | 4.296 | — | — | 30.608 | 142.068 | 54.574 |

These preliminary timings describe the specific configurations tested. Performance depends on the software version, numerical algorithm, operator representation, threading and hardware. The AIforDMRG timings use the code in this release. The other software versions and measurement settings are documented in the full results. We welcome reproducible suggestions for improved benchmark configurations. See the [complete benchmark results](benchmark/RESULTS.md) for additional models, measurement conditions, recorded numerical results and disk-backed performance.

## Build and test

Builds are tested on Linux x86-64 with AVX2/FMA, Intel oneAPI C++ (`icpx`), oneMKL, OpenMP, a GCC C++ standard library, binutils and Bash. Run the build script from the repository root.

```bash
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

## Run a Hubbard cylinder

The standalone CLI supports the real Fermi–Hubbard model. Set the thread count in each example to suit your CPU allocation. This example uses an 8×4 cylinder, open along the length and periodic around the circumference, with 28 electrons, U/t=8 and total spin S=0.

```bash
mkdir -p runs/hubbard
build/native/dmrg hubbard \
    --length 8 --width 4 --periodic 1 --t 1 --U 8 --N 28 \
    --mode chargesu2 --twoS 0 \
    --cap 256 --sweeps 20 --threads 8 --fixed-krylov 5 \
    --energy-tol 1e-7 --stable-sweeps 3 \
    --checkpoint runs/hubbard/state.restart \
    --save-state runs/hubbard/state.mps > runs/hubbard/sweeps.jsonl
```

| Option | Meaning |
|---|---|
| `--mode chargesu2` | Charge U(1) × spin SU(2) |
| `--mode chargesz --sz 0` | Charge U(1) × spin U(1), with 2Sz=0. Use this in place of `--mode chargesu2 --twoS 0`. |
| `--mode charge` | Charge U(1) only |
| `--cap` | Maximum retained bond dimension in the chosen representation |
| `--sweeps` | Maximum number of complete left-right-left sweeps |
| `--fixed-krylov` | Local maximum Krylov subspace dimension |
| `--energy-tol`, `--stable-sweeps` | Stop after the energy change per site is below the tolerance for the specified number of consecutive sweeps |
| `--threads` | CPU thread budget |
| `--seed` | Reproducible random initial MPS seed |

In SU(2) mode, `--twoS` is twice the total spin and the cap counts entire multiplets. In Abelian modes the cap counts individual bond states. Every sweep reports the actual dimensions, energy, residual, discarded weight and elapsed time as JSON Lines records. SU(2) output also includes `center_full_dimension` and `max_full_dimension`, which count the full magnetic states.

The CLI initializes a random MPS in the requested sector by default. Use `--import-mps FILE` to start from a saved wavefunction. Omitting `--fixed-krylov` selects the residual-controlled local solver, which also checks the residual for convergence. Run `build/native/dmrg --help` for the CLI options.

## Define your own Hamiltonian

For general models, include the public header `aifordmrg.hpp`. Here is a twelve-site J₁–J₂ spin chain in the total-spin singlet sector. Save it as `my_model.cpp`.

```cpp
#include "aifordmrg.hpp"
#include <iostream>

using namespace aifordmrg;

int main() {
    constexpr int L = 12;
    OpSum H(spin_half_sites(L));

    auto exchange = [&](int i, int j, double J) {
        H.add(J, Sz(i), Sz(j));
        H.add(0.5 * J, Sp(i), Sm(j));
        H.add(0.5 * J, Sm(i), Sp(j));
    };
    for (int i = 0; i + 1 < L; ++i) exchange(i, i + 1, 1.0);
    for (int i = 0; i + 2 < L; ++i) exchange(i, i + 2, 0.4);

    auto psi0 = random_mps(H.sites, SpinSU2{0}, 16, 123);
    Options opts;
    opts.cap = 128;
    opts.sweeps = 20;
    opts.threads = 8;
    opts.fixed_krylov = 5;

    auto result = dmrg(H, std::move(psi0), opts);
    std::cout << result.energy() << '\n';
    save_state("state.mps", result.state);
}
```

Compile and run the program from the repository root.

```bash
icpx --gcc-toolchain=/usr -std=c++20 -O3 -march=haswell \
    -fp-model=precise -qopenmp -qmkl=parallel -Isrc \
    my_model.cpp build/native/libaifordmrg.a -lstdc++fs -o build/native/my_model
build/native/my_model
```

Site indices start at zero. Electron operators include `c(i, Up)`, `cdag(i, Down)`, `n(i)`, `nup(i)`, `ndn(i)`, `Sz(i)`, `Sp(i)` and `Sm(i)`. A product acts on a ket from right to left. Use `local_matrix(i, matrix, odd, name)` to register a custom real local operator. The compiler checks the complete Hamiltonian for Hermiticity and compatibility with the chosen global symmetry.

| Site type | Symmetry sector | Conserved quantities |
|---|---|---|
| `electron_sites(L)` | `ChargeSz{N, twoSz}` | N, 2Sz |
| `electron_sites(L)` | `Charge{N}` | N |
| `electron_sites(L)` | `ChargeSpinSU2{N, twoS}` | N, 2S |
| `spin_half_sites(L)` | `SpinSz{twoSz}` | 2Sz |
| `spin_half_sites(L)` | `SpinSU2{twoS}` | 2S |

All five symmetry modes have passed independent exact-diagonalization checks in both real FP64 and Complex128 arithmetic. `Result` exposes `state`, `energy()`, `history`, `converged`, `stopped` and `center`.

## User guide

The [detailed user guide](docs/USAGE.md) covers [local operator conventions](docs/models.md#local-operators-and-conventions), [Complex128](docs/complex.md), [random and product initial MPS and warm starts](docs/initial-states.md), [sweep schedules](docs/sweeps.md#sweep-schedules), [observers](docs/observers.md), [observables and measurements](docs/observables.md), [checkpoints and resumption](docs/checkpoints.md), and [disk-backed environments](docs/disk.md).

## Examples and library layout

```bash
mkdir -p runs/examples
build/native/custom_example
build/native/initial_state_example runs/examples/initial.mps
build/native/complex_example runs/examples/complex.mps
build/native/research_example runs/examples/research.mps 64 4
build/native/spin_cylinder auto 256 6 8 0
```

Pass an optional scratch directory to either research example to enable disk-backed environments.

```bash
build/native/research_example runs/examples/research-disk.mps 64 4 /tmp
build/native/complex_example runs/examples/complex-disk.mps /tmp
```

| Example | What it demonstrates |
|---|---|
| [custom_example.cpp](example/custom_example.cpp) | Custom electron and spin Hamiltonians, five symmetry modes, local operators |
| [initial_state_example.cpp](example/initial_state_example.cpp) | Random, Abelian product and SU(2) coupled states, saving and warm starts |
| [complex_example.cpp](example/complex_example.cpp) | Complex128 Hubbard ring with flux, complex correlations and optional disk environments |
| [research_example.cpp](example/research_example.cpp) | Hubbard cylinder, sweep schedules, post-expansion, checkpoints, measurements and optional disk environments |
| [spin_cylinder_example.cpp](example/spin_cylinder_example.cpp) | J₁–J₂ cylinder and sweep performance measurements |

`src/aifordmrg.hpp` is the public umbrella header. It includes `solver.hpp` (real MPS, DMRG, measurements), `complex.hpp` (complex MPS and DMRG), `model.hpp` (sites and operators) and `examples.hpp` (Hubbard and geometry helpers). `src/main.cpp` implements the standalone Hubbard command-line executable.

Install the library to a local prefix for use in other projects.

```bash
bash scripts/install.sh build/native "$HOME/.local"
```

Use `#include <aifordmrg/aifordmrg.hpp>` with the installed library. In the compilation command above, replace `-Isrc` with `-I"$HOME/.local/include"` and the static-library path with `-L"$HOME/.local/lib" -laifordmrg`.

Detailed performance comparisons are in [benchmark/RESULTS.md](benchmark/RESULTS.md). See the [benchmark instructions](benchmark/README.md) for reproduction drivers and [test/](test/) for regression tests.

AIforDMRG is licensed under [Apache-2.0](LICENSE).

## Documentation development

The documentation is built from Markdown using MkDocs and Material for MkDocs. To preview changes locally, run from the repository root.

```bash
python3 -m venv .venv-docs
source .venv-docs/bin/activate
python -m pip install -r docs/requirements.txt
python -m mkdocs serve
```

Run `python -m mkdocs build --strict` to validate the website. GitHub Actions builds documentation changes in pull requests and publishes the website after changes merge into `main`.

## AI Usage

*AIforDMRG* has been developed using Codex with the following AI model configurations.

- **6.3-Astra** (`xhigh` reasoning effort)
- **6.2-Sol** (`xhigh` reasoning effort)

AI agents carry out algorithm design, implementation, numerical validation, profiling, benchmarking and iterative performance optimization under human scientific direction.

## Citation

If you use this software in your research, please cite the following entry.

```bibtex
@software{liu2026aifordmrg,
  author = {Liu, Zhaochen},
  title = {AIforDMRG: An AI-Developed High-Performance Density Matrix Renormalization Group Library},
  year = {2026},
  url = {https://github.com/liuzhaochen/AIforDMRG}
}
```
