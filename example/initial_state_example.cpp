#include "aifordmrg.hpp"
#include <iomanip>
#include <iostream>

using namespace aifordmrg;

// A four-site Hubbard chain at half filling. Run this example to compare
// three ways of preparing an MPS and to continue from a saved wavefunction.
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("initial_state_example OUTPUT_MPS");
        const std::string path = argv[1];
        constexpr int L = 4;
        const auto sites = electron_sites(L);
        auto H = hubbard(L, cylinder_bonds(L, 1, false),
                         std::vector<Real>(L, 4.0), std::vector<Real>(L, 0.0));

        // 1. Random MPS in the charge N=4, total-spin S=0 sector.
        // The third argument sets the initial multiplet cap, and the fourth
        // is the reproducible random seed. The solver cap is set separately.
        auto random = random_mps(sites, ChargeSpinSU2{4, 0}, 4, 123);

        // 2. U(1) x U(1) product MPS. Local electron states are encoded as
        // 0=empty, 1=up, 2=down, 3=double. This is |up down up down>.
        std::vector<int> neel = {1, 2, 1, 2};
        auto product = product_mps(sites, ChargeSz{4, 0}, neel);

        // 3. U(1) x SU(2) coupled state. Local irreps are encoded as
        // 0=empty, 1=single, 2=double. Each intermediate spin is 2*S on
        // a bond, including both boundaries. This path couples sites
        // (0,1) and (2,3) into two singlets.
        std::vector<int> occupations = {1, 1, 1, 1};
        std::vector<int> bond_twoS = {0, 1, 0, 1, 0};
        auto coupled = product_mps(sites, ChargeSpinSU2{4, 0}, occupations, bond_twoS);

        // All three initial states are normalized and right canonical.
        // The sector is inferred from the supplied MPS by dmrg().
        Options opts;
        opts.cap = 32;
        opts.sweeps = 12;
        opts.threads = 1;
        opts.fixed_krylov = 5;
        auto random_result = dmrg(H, std::move(random), opts);
        auto product_result = dmrg(H, std::move(product), opts);
        auto coupled_result = dmrg(H, std::move(coupled), opts);

        // A saved MPS can start a new optimization. Its symmetry and site
        // representation travel with the file, and the solver rebuilds H.
        save_state(path, coupled_result.state);
        auto warm = load_state(path);
        opts.sweeps = 2;
        auto continued = dmrg(H, std::move(warm), opts);

        std::cout << std::setprecision(16)
                  << "Random SU(2) initial state: E = " << random_result.energy() << '\n'
                  << "Abelian product initial state: E = " << product_result.energy() << '\n'
                  << "SU(2) coupled initial state: E = " << coupled_result.energy() << '\n'
                  << "Continued from saved MPS: E = " << continued.energy() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
