#include "aifordmrg.hpp"
#include <iomanip>
#include <iostream>

using namespace aifordmrg;

// Hubbard ring with a genuine Peierls flux. Spin-independent hopping
// phases preserve charge U(1) and spin SU(2).
int main(int argc, char** argv) {
    try {
        if (argc != 2 && argc != 3)
            throw std::invalid_argument("complex_example OUTPUT_MPS [DISK_PATH]");
        constexpr int L = 6;
        const Real flux = 0.7;
        const Complex hopping = std::polar(1.0, flux / L);
        ComplexOpSum H(electron_sites(L));

        // Every directed hopping amplitude is paired with its conjugate.
        for (int i = 0; i < L; ++i) {
            int j = (i + 1) % L;
            for (auto spin : {Up, Down}) {
                H.add(-hopping, cdag(i, spin), c(j, spin));
                H.add(-std::conj(hopping), cdag(j, spin), c(i, spin));
            }
            H.add(4.0, nup(i), ndn(i));
        }

        // Complex Gaussian initial MPS, in the N=L, S=0 sector.
        auto psi0 = random_complex_mps(H.sites, ChargeSpinSU2{L, 0}, 16, 123);
        ComplexOptions opts;
        opts.cap = 128;
        opts.sweeps = 20;
        opts.threads = 4;
        opts.fixed_krylov = 5;
        opts.energy_tol = 1e-10;
        opts.checkpoint = std::string(argv[1]) + ".restart";

        // Complex128 uses the same disk environment options as real FP64.
        // Pass a node-local scratch path such as /tmp to enable this mode.
        if (argc == 3) {
            opts.disk_environments = true;
            opts.environment_disk_path = argv[2];
            opts.environment_cache_bytes = 0;
            opts.environment_disk_limit_bytes = 0;
        }

        auto result = dmrg(H, std::move(psi0), opts);
        save_state(argv[1], result.state);

        // A non-Hermitian hopping observable can have a complex expectation.
        ComplexOpSum correlation(H.sites);
        correlation.add(1.0, cdag(0, Up), c(1, Up));
        MeasurementOptions measure{.threads = 4, .center = result.center};
        auto value = expectation(result.state, correlation, measure);
        std::cout << std::setprecision(16) << "Energy: " << result.energy() << '\n'
                  << "Hopping correlation: " << value << '\n'
                  << "Entropy: " << entanglement_entropy(result.state, L / 2, measure) << '\n';
        if (opts.disk_environments) {
            const auto& io = result.disk_profile;
            std::cout << "Peak disk files: " << io.peak_files << '\n'
                      << "Peak disk bytes: " << io.peak_file_bytes << '\n'
                      << "Disk reads/writes (bytes): " << io.read_bytes << '/' << io.write_bytes << '\n'
                      << "I/O wait (seconds): " << io.wait_seconds << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
