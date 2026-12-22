# Getting started

Build the library first using the [installation instructions](installation.md). The standalone command runs a real Hubbard model. For other Hamiltonians, use the public C++ interface.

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
    opts.verbose = true;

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

See [Hamiltonians and symmetries](models.md) for operator conventions, [initial MPS](initial-states.md) for starting states, and [sweep controls](sweeps.md) for convergence and progress output.
