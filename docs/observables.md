# Observables and measurements

The C++ measurement interface accepts any supported `OpSum` observable on a `State`. It also supports `ComplexOpSum` and `ComplexState` for Complex128 calculations. Operators use the same site indexing, fermionic order and local matrix conventions as the [Hamiltonian interface](models.md).

Measurements are independent of the DMRG algorithm. They work with an optimized MPS, a saved wavefunction, or the state inside an [observer callback](observers.md#measure-physical-observables-during-dmrg). Expectation values are normalized by the MPS norm and the real interface supports general real operator products, including non-Hermitian products.

## Evaluate a single observable

After calling `dmrg`, use `result.state` and `result.center`. For example, to calculate a rotationally invariant spin correlation,

$$
\langle \mathbf{S}_i\cdot\mathbf{S}_j\rangle
= \left\langle S_i^z S_j^z + \frac{1}{2}(S_i^+ S_j^- + S_i^- S_j^+)\right\rangle.
$$

```cpp
const State& psi = result.state;
MeasurementOptions m{.threads = opts.threads, .center = result.center};
OpSum correlation(H.sites);
correlation.add(1.0, Sz(0), Sz(1));
correlation.add(0.5, Sp(0), Sm(1));
correlation.add(0.5, Sm(0), Sp(1));

const Real spin_corr = expectation(psi, correlation, m);
std::cout << spin_corr << '\n';
```

Use the same interface to measure a local density, double occupation, a hopping correlation or other operator products. For an electron model, the following objects represent $n_i$, $n_{i\uparrow}n_{i\downarrow}$, $c_{i\uparrow}^\dagger c_{j\uparrow}$, and the pair correlation $\Delta_i^\dagger\Delta_j$ with $\Delta_i = c_{i\downarrow}c_{i\uparrow}$.

```cpp
const int i = 0, j = 1;
OpSum density(H.sites), doublon(H.sites), hopping(H.sites), pair(H.sites);
density.add(1.0, n(i));
doublon.add(1.0, double_occ(i));
hopping.add(1.0, cdag(i, Up), c(j, Up));
pair.add(1.0, cdag(i, Up), cdag(i, Down), c(j, Down), c(j, Up));

const auto values = expectations(psi, {density, doublon, hopping, pair}, m);
```

In SU(2) mode, expectation values are averaged over the target total-spin multiplet. For instance, the scalar spin correlation above has the same value in every magnetic component. Individual non-scalar observables are projected onto the conserved scalar sector. To target a specified spin projection in the optimization, use an Abelian representation with fixed $S_z$.

## Batch measurements and shared contractions

`expectations` evaluates an ordered vector of observables. Common contraction prefixes are reused by default to reduce the work when measuring many related quantities. The order of the returned values matches the order of the supplied observables.

Here is a complete program that reads an electron MPS from disk and measures densities and spin correlations with an anchor site. It can be compiled independently of the DMRG program. Save it as `measure.cpp`.

```cpp
#include "aifordmrg.hpp"
#include <iomanip>
#include <iostream>
#include <vector>

using namespace aifordmrg;

int main() {
    const State psi = load_state("runs/chain/state.mps");
    const auto sites = psi.H.sites;
    const int L = sites.count, anchor = L / 2;
    std::vector<OpSum> ops;
    for (int i = 0; i < L; ++i) {
        OpSum density(sites), spin(sites), pair(sites);
        density.add(1.0, n(i));
        spin.add(1.0, Sz(anchor), Sz(i));
        spin.add(0.5, Sp(anchor), Sm(i));
        spin.add(0.5, Sm(anchor), Sp(i));
        pair.add(1.0, cdag(anchor, Up), cdag(anchor, Down),
                 c(i, Down), c(i, Up));
        ops.push_back(std::move(density));
        ops.push_back(std::move(spin));
        ops.push_back(std::move(pair));
    }

    MeasurementProfile profile;
    MeasurementOptions m{.threads = 1, .center = 0, .profile = &profile};
    const auto values = expectations(psi, ops, m);
    std::cout << std::setprecision(16)
              << "site density spin_correlation pair_correlation\n";
    for (int i = 0; i < L; ++i) {
        std::cout << i << ' ' << values[3 * i] << ' '
                  << values[3 * i + 1] << ' ' << values[3 * i + 2] << '\n';
    }
    std::cerr << "Measurement time: " << profile.seconds << " s\n";
}
```

Compile and run from the repository root with the oneAPI environment loaded.

```bash
icpx --gcc-toolchain=/usr -std=c++20 -O3 -march=haswell \
    -fp-model=precise -qopenmp -qmkl=parallel -Isrc \
    measure.cpp build/native/libaifordmrg.a -lstdc++fs -o build/native/measure
build/native/measure > runs/chain/observables.txt
```

This program uses the state produced by the [checkpoint tutorial](checkpoints.md#custom-c-program), or any compatible saved electron MPS at the same path. A loaded MPS is right-canonical with center zero. The measurement options are

| Field | C++ type | Default | Description |
|---|---|---|---|
| `threads` | `int` | 1 | CPU thread budget |
| `center` | `int` | -1 | Known orthogonality center. Use `-1` for an unknown center, which contracts both sides explicitly |
| `share_prefix` | `bool` | `true` | Reuse common contractions across observables in a batch |
| `profile` | `MeasurementProfile*` | `nullptr` | Optional pointer to a `MeasurementProfile` for timing and transfer counters |

Use `share_prefix = false` to evaluate a batch with independent contraction paths. The profile includes `seconds`, `operator_transfers`, `shared_transfers` and `density_transfers`.

## Entanglement and energy variance

```cpp
const int cut = H.sites.count / 2;
const auto spectrum = schmidt_spectrum(psi, cut, m);
const Real entropy = entanglement_entropy(psi, cut, m);
const Real energy_variance = variance(psi, H, m);
```

The cut is the number of sites to the left of the partition, between `cut-1` and `cut` (both site indices are zero-based). `schmidt_spectrum` returns a vector of `SchmidtValue` records with a quantum-number `sector`, the normalized `probability` and the magnetic `degeneracy`. In Abelian modes the degeneracy is one. In SU(2), `probability` is the total weight of the multiplet, distributed over its magnetic states. The entropy incorporates this degeneracy,

$$
S=-\sum_a p_a\log\left(\frac{p_a}{g_a}\right).
$$

`variance(psi, H, m)` evaluates $\langle(H-\langle H\rangle)^2\rangle$ for a Hermitian Hamiltonian. This can require a larger MPO and may cost considerably more than a single expectation value. Use `overlap(bra, ket, threads)` to compute wavefunction overlaps between compatible MPS.

## Complex calculations

For a complex MPS, use `ComplexOpSum` for the observable and the overloaded measurement functions.

```cpp
ComplexOpSum correlation(H.sites);
correlation.add(1.0, cdag(0, Up), c(1, Up));
MeasurementOptions m{.threads = opts.threads, .center = result.center};
const Complex value = expectation(result.state, correlation, m);
std::cout << "Hopping: " << value << '\n';
```

The `H` and `result` in this snippet are a `ComplexOpSum` and `ComplexResult`. General expectation values and overlaps are complex, while the energy variance and entanglement entropy are real. Use `load_complex_state` to analyze saved complex states. See [Complex Hamiltonians](complex.md) and [complex_example.cpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/example/complex_example.cpp).

## Standalone Hubbard CLI

The CLI can measure density, double occupation, spin, density and pair correlations and entropy from a saved state, independently of DMRG.

```bash
build/native/dmrg hubbard --length 8 --width 4 --periodic 1 \
    --N 28 --t 1 --U 8 --mode chargesu2 --twoS 0 --threads 8 \
    --import-mps runs/hubbard/state.mps --measure-only 1 \
    --measure-anchor 12 --entropy-cut 16
```

Add `--variance 1` for the energy variance. In a custom program, call the general C++ measurement functions shown above to define and evaluate your own observables. A full workflow using schedules, checkpoints and measurements is also available in [research_example.cpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/example/research_example.cpp).
