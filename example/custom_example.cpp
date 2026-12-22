#include "aifordmrg.hpp"
#include <array>
#include <iomanip>
#include <iostream>

using namespace aifordmrg;

// Define interacting electron and spin Hamiltonians directly with OpSum.
int main() {
    // Extended Hubbard model on an arbitrary four-site graph. Site indices
    // start at zero. Each bond has its own hopping t and interaction V.
    struct Bond { int i, j; double t, V; };
    std::array<Bond, 4> bonds{{{0, 1, 1.0, 0.2}, {1, 2, 0.9, 0.1},
                               {2, 3, 1.1, 0.2}, {0, 3, 0.7, 0.1}}};
    OpSum H(electron_sites(4));
    for (auto [i, j, t, V] : bonds) {
        // Hopping in both directions for each spin. Fermionic signs are
        // handled automatically by the Hamiltonian compiler.
        for (auto spin : {Up, Down}) {
            H.add(-t, cdag(i, spin), c(j, spin));
            H.add(-t, cdag(j, spin), c(i, spin));
        }
        H.add(V, n(i), n(j));
    }
    for (int i = 0; i < 4; ++i) H.add(8.0, nup(i), ndn(i));

    // Register a custom real local matrix in the electron basis
    // |empty>, |up>, |down>, |double>. false denotes an even operator.
    Mat registered_density(4, 4);
    registered_density(1, 1) = 1;
    registered_density(2, 2) = 1;
    registered_density(3, 3) = 2;
    H.add(0.13, local_matrix(2, registered_density, false, "density"));

    Options opts;
    opts.cap = 64;
    opts.threads = 1;
    // Passing a symmetry sector creates a random initial MPS automatically.
    // The same Hamiltonian is compiled for each selected symmetry. The SU(2)
    // cap counts multiplets, while the Abelian caps count magnetic states.
    auto electron = dmrg(H, ChargeSz{4, 0}, opts);
    auto charge = dmrg(H, Charge{4}, opts);
    auto electron_su2 = dmrg(H, ChargeSpinSU2{4, 0}, opts);

    // Spin-1/2 Heisenberg chain: S_i . S_j = Sz_i Sz_j +
    // (S+_i S-_j + S-_i S+_j)/2. Use fixed 2*Sz=0 or total 2*S=0.
    OpSum K(spin_half_sites(6));
    for (int i = 0; i < 5; ++i) {
        K.add(1.0, Sz(i), Sz(i + 1));
        K.add(0.5, Sp(i), Sm(i + 1));
        K.add(0.5, Sm(i), Sp(i + 1));
    }
    auto spin = dmrg(K, SpinSz{0}, opts);
    auto spin_su2 = dmrg(K, SpinSU2{0}, opts);

    // Result contains the optimized MPS, energy and sweep history.
    std::cout << std::setprecision(16) << "ChargeSz E = " << electron.energy()
              << "\nCharge E = " << charge.energy() << "\nSpinSz E = " << spin.energy()
              << "\nChargeSpinSU2 E = " << electron_su2.energy()
              << "\nSpinSU2 E = " << spin_su2.energy() << '\n';
    return (electron.converged && charge.converged && spin.converged &&
            electron_su2.converged && spin_su2.converged) ? 0 : 1;
}
