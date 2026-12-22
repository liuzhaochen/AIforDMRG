#include "aifordmrg.hpp"
#include <iomanip>
#include <iostream>

using namespace aifordmrg;

// Complete research workflow: ramp up an SU(2) Hubbard MPS, refine it
// with post-expansion, optionally store environments on disk, save it
// and measure multiple observables.
int main(int argc, char** argv) {
    try {
        if (argc != 4 && argc != 5)
            throw std::invalid_argument("research_example OUTPUT_MPS CAP THREADS [DISK_PATH]");
        std::string path = argv[1];
        int cap = std::stoi(argv[2]);
        int threads = std::stoi(argv[3]);

        // 6 x 2 cylinder, open along x and periodic along y, with U=8,
        // t=1, zero on-site potentials and 10 electrons in a spin singlet.
        constexpr int L = 12;
        const auto sites = electron_sites(L);
        auto H = hubbard(L, cylinder_bonds(6, 2, true),
                         std::vector<Real>(L, 8), std::vector<Real>(L, 0));
        ChargeSpinSU2 symmetry{10, 0};
        int initial_cap = std::max(1, cap / 4);

        // Create the initial MPS explicitly. Its initial multiplet cap is
        // independent of the later DMRG sweep caps.
        auto initial = random_mps(sites, symmetry, initial_cap, 2026);

        Options opts;
        opts.threads = threads;
        opts.stable_sweeps = 3;
        opts.checkpoint = path + ".restart";

        // An optional node-local scratch directory enables disk environments.
        // Each bond cut has a reusable file slot. The active tensors stay in
        // RAM and the default asynchronous I/O overlaps the local calculation.
        if (argc == 5) {
            opts.disk_environments = true;
            opts.environment_disk_path = argv[4];  // For example, /tmp.
            opts.environment_cache_bytes = 0;    // Minimal working window.
            opts.environment_disk_limit_bytes = 0; // Automatic disk budget.
            // To set a 200 GiB disk limit: opts.environment_disk_limit_bytes = 200ULL << 30;
        }

        // Each stage specifies the number of sweeps, target cap, local
        // Krylov dimension and relative discarded-weight cutoff.
        // The last stage reserves 5% of the cap for RSVD expansion.
        opts.schedule = {
            {.sweeps = 2, .cap = initial_cap, .fixed_krylov = 3,
             .cutoff = 1e-10, .algorithm = "two-site"},
            {.sweeps = 3, .cap = cap, .fixed_krylov = 5,
             .cutoff = 1e-12, .algorithm = "two-site"},
            {.sweeps = 4, .cap = cap, .fixed_krylov = 5,
             .cutoff = 1e-12, .expansion_fraction = 0.05,
             .expansion_alpha = 0.001, .algorithm = "post-expansion"}
        };

        // The observer is called at safe local-update boundaries. Here
        // it reports completed sweeps and the actual retained multiplets.
        opts.observer = [](const ObserverEvent& e) {
            if (e.sweep_complete)
                std::cerr << "sweep " << e.sweep.index << " energy "
                          << std::setprecision(15) << e.sweep.energy
                          << " cap " << e.sweep.states << '\n';
            return ObserverDecision{};
        };

        auto result = dmrg(H, std::move(initial), opts);
        if (result.stopped) return 75;

        if (opts.disk_environments) {
            const auto& io = result.disk_profile;
            std::cout << "# disk_peak_files " << io.peak_files
                      << "\n# disk_peak_bytes " << io.peak_file_bytes
                      << "\n# disk_read_bytes " << io.read_bytes
                      << "\n# disk_write_bytes " << io.write_bytes
                      << "\n# disk_wait_seconds " << io.wait_seconds << '\n';
        }

        // The restart file also stores partial-sweep progress. The saved
        // MPS is a portable wavefunction for later calculations or analysis.
        save_state(path, result.state);
        auto psi = load_state(path);

        // Loaded states are right canonical with orthogonality center 0.
        MeasurementOptions measurement{.threads = threads, .center = 0};
        const int anchor = L / 2;
        std::vector<OpSum> ops;
        for (int i = 0; i < L; ++i) {
            OpSum density(sites), spin(sites), pair(sites);
            density.add(1, n(i));

            // Rotationally invariant spin correlation <S_anchor . S_i>.
            spin.add(1, Sz(anchor), Sz(i));
            spin.add(0.5, Sp(anchor), Sm(i));
            spin.add(0.5, Sm(anchor), Sp(i));

            // On-site singlet pair correlation <Delta^dagger_anchor Delta_i>.
            pair.add(1, cdag(anchor, Up), cdag(anchor, Down), c(i, Down), c(i, Up));
            ops.push_back(std::move(density));
            ops.push_back(std::move(spin));
            ops.push_back(std::move(pair));
        }

        // Batched expectations automatically share common contractions.
        // Values are returned in the order the observables were supplied.
        auto values = expectations(psi, ops, measurement);
        std::cout << std::setprecision(16)
                  << "# energy " << expectation(psi, H, measurement)
                  << "\n# entropy " << entanglement_entropy(psi, L / 2, measurement)
                  << "\nsite density spin_correlation pair_correlation\n";
        for (int i = 0; i < L; ++i)
            std::cout << i << ' ' << values[3 * i] << ' '
                      << values[3 * i + 1] << ' ' << values[3 * i + 2] << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
