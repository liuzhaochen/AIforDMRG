# User guide

The [main README](../README.md) contains build instructions, a Hubbard CLI example and a complete custom-model C++ program. The following sections describe the additional research interfaces.

## Local operators and conventions

Site indices start at zero. Electron Fock modes are ordered by site, with spin up preceding spin down on each site. A product passed to `OpSum::add` acts on a ket from right to left. The library inserts fermionic parity strings for odd operators across sites.

Use `Mat` for real registered local matrices and `ComplexMat` for complex matrices. The element `matrix(i,j)` is the matrix element from basis state `j` to basis state `i`. Supply a 4×4 matrix in the electron basis (empty, up, down, double) or a 2×2 matrix in the spin basis (up, down), including when selecting SU(2). Specify `odd=true` for a parity-changing electron operator and `odd=false` for an even operator. The full Hamiltonian must be Hermitian and compatible with the selected symmetry.

For example, the following constructs a real local double-occupation operator (equivalent to `double_occ(0)`).

```cpp
OpSum H(electron_sites(4));
Mat doublon(4, 4);
doublon(3, 3) = 1.0;
H.add(8.0, local_matrix(0, doublon, false, "doublon"));
```

## Complex Hamiltonians

Complex128 is available through the C++ API using `ComplexOpSum` for complex coefficients and local matrices. The standalone Hubbard CLI uses real FP64 arithmetic. For example, a Peierls hopping term uses `std::polar(t, phi)` in one direction and its complex conjugate in the reverse direction. Both spin components can have the same phase to preserve SU(2). See [complex_example.cpp](../example/complex_example.cpp) for a complete Hubbard ring with flux.

Use `random_complex_mps` or `product_complex_mps` for the initial state, and call `dmrg` with the same symmetry selections and numerical sweep controls. `ComplexOptions` also provides `complex_observer` for complex MPS callbacks. `save_state` is overloaded for complex states, and `load_complex_state` loads complex files or promotes existing real MPS files. Overlaps, amplitudes and general expectation values return `std::complex<double>`. Energies, truncation weights and entropies are real.

For complex calculations, use the automatic contraction strategy and SVD selection. Two-site updates support Hermitian Gram decomposition with direct complex SVD fallback. Post-expansion uses complex SVD and matrix-free randomized products. The randomized expansion approach is described by Ian P. McCulloch and Jesse J. Osborne (2024). [arXiv:2403.00562](https://arxiv.org/abs/2403.00562).

## Choose an initial MPS

The MPS input and the optimization cap can be chosen independently. The following examples use a four-site, half-filled electron system. For the DMRG calls, define `H` on these four electron sites and choose `Options opts` as in the [main README](../README.md#define-your-own-hamiltonian).

### Random MPS

```cpp
auto sites = electron_sites(4);
auto psi0 = random_mps(sites, ChargeSpinSU2{4, 0}, 4, 123);
```

The last two arguments are the initial cap and random seed. Calling `dmrg(H, ChargeSpinSU2{4, 0}, opts)` also creates a random MPS automatically, using the first stage cap and `opts.seed`.

### Product MPS

For U(1)×U(1), choose the actual local occupations and spins. The vector below represents |↑↓↑↓⟩ in the N=4, Sz=0 sector.

```cpp
std::vector<int> config = {1, 2, 1, 2};
auto psi0 = product_mps(sites, ChargeSz{4, 0}, config);
```

For U(1)×SU(2), specify the local irreps and optionally the intermediate doubled spins. The following state has two spin singlet pairs, on sites (0,1) and (2,3).

```cpp
std::vector<int> occupations = {1, 1, 1, 1};
std::vector<int> bond_twoS = {0, 1, 0, 1, 0};
auto psi0 = product_mps(sites, ChargeSpinSU2{4, 0},
                        occupations, bond_twoS);
```

The SU(2) fusion path has L+1 entries, starts with spin zero, ends with the target doubled spin and specifies how the local multiplets are coupled. If omitted, the library selects an allowed path.

| Site type | Local state indices |
|---|---|
| Electron, Abelian | 0 = empty, 1 = up, 2 = down, 3 = double |
| Electron, SU(2) | 0 = empty, 1 = single (spin 1/2), 2 = double |
| Spin-1/2, Abelian | 0 = up, 1 = down |
| Spin-1/2, SU(2) | 0 = spin-1/2 multiplet |

### Warm start

```cpp
auto psi0 = load_state("state.mps");
auto result = dmrg(H, std::move(psi0), opts);
```

All three methods produce a normalized right-canonical MPS with orthogonality center zero. The initial state determines the solver's symmetry sector. A saved MPS may be reused with a different Hamiltonian on compatible sites.

Run [initial_state_example.cpp](../example/initial_state_example.cpp) to see all three initial states optimized and a wavefunction reloaded for continuation.

## Sweep schedules

Increase the cap, adjust the solver and optionally switch to single-site post-expansion during one calculation. The environment is reused across stages with the same algorithm.

```cpp
Options opts;
opts.threads = 8;
opts.schedule = {
    {.sweeps=4, .cap=128, .fixed_krylov=3, .algorithm="two-site"},
    {.sweeps=4, .cap=256, .fixed_krylov=5, .algorithm="two-site"},
    {.sweeps=8, .cap=512, .fixed_krylov=5, .cutoff=1e-10,
     .expansion_fraction=0.05, .expansion_alpha=0.001,
     .algorithm="post-expansion"}
};
auto result = dmrg(H, std::move(psi0), opts);
```

Each stage specifies the number of complete sweeps. Omitted controls inherit the values in `Options`. The final stage uses the convergence criteria for early stopping. The optional `cutoff` targets the relative discarded squared Schmidt weight, subject to the hard cap. Post-expansion reserves part of the total cap for newly added directions.

For the CLI, put the stages in a text file such as `schedule.txt` and pass `--schedule schedule.txt`. The schedule defines the sweep count and stage caps.

```text
# sweeps cap fixed_krylov algorithm cutoff [expansion_fraction expansion_alpha]
4 128 3 two-site 1e-10
4 256 5 two-site 1e-10
8 512 5 post-expansion 1e-10 0.05 0.001
```

## Measure observables

Use `OpSum` to construct observables just as for Hamiltonians. The following code measures spin correlations and entanglement.

```cpp
const State& psi = result.state;
MeasurementOptions m{.threads=8, .center=result.center};
OpSum correlation(H.sites);
correlation.add(1.0, Sz(0), Sz(1));
correlation.add(0.5, Sp(0), Sm(1));
correlation.add(0.5, Sm(0), Sp(1));

auto spin_corr = expectation(psi, correlation, m);
auto entropy = entanglement_entropy(psi, H.sites.count / 2, m);
auto spectrum = schmidt_spectrum(psi, H.sites.count / 2, m);
auto energy_variance = variance(psi, H, m);
```

Use `expectations(psi, observables, m)` for a batch of correlations with shared contractions. `center=-1` is available for an unknown orthogonality center. Expectations are normalized by the MPS norm. SU(2) expectations are averaged over the target spin multiplet, and entropy includes magnetic degeneracies. Exact variance may require a larger MPO.

The Hubbard CLI can measure density, double occupation, spin, density and pair correlations and entropy from a saved state, independently of DMRG.

```bash
build/native/dmrg hubbard --length 8 --width 4 --periodic 1 \
    --N 28 --t 1 --U 8 --mode chargesu2 --twoS 0 --threads 8 \
    --import-mps runs/hubbard/state.mps --measure-only 1 \
    --measure-anchor 12 --entropy-cut 16
```

Add `--variance 1` for the energy variance.

## Save and resume long calculations

A `.mps` file stores a normalized right-canonical wavefunction at center zero for measurement or warm starts. `save_state` requires that canonical form. A `.restart` checkpoint additionally stores the active sweep, center, next local update and convergence state.

Use `--checkpoint FILE --checkpoint-seconds 900` for periodic checkpointing within a sweep. With checkpointing enabled, `--time-limit-seconds`, SIGUSR1, SIGTERM and SIGINT allow the program to save at the next safe local update. Continue with the same physical arguments and `--resume FILE`. The sweep count is the total target across the original and resumed runs. At a completed sweep boundary the cap or algorithm can be changed. For example, extend the Hubbard calculation in the main README to 40 total sweeps using its restart file. Setting `--stable-sweeps 41` permits continuation even if the earlier run met its energy convergence criterion.

```bash
build/native/dmrg hubbard \
    --length 8 --width 4 --periodic 1 --t 1 --U 8 --N 28 \
    --mode chargesu2 --twoS 0 --cap 256 --sweeps 40 --threads 8 \
    --fixed-krylov 5 --energy-tol 1e-7 --stable-sweeps 41 \
    --resume runs/hubbard/state.restart \
    --save-state runs/hubbard/state.mps > runs/hubbard/continued.jsonl
```

The [resumable job launcher](../scripts/run_resumable.sh) automatically uses an existing checkpoint and keeps separate attempt logs. The CLI returns exit status 75 on a handled early stop.

For C++, set `opts.checkpoint`, `opts.checkpoint_seconds` and `opts.resume`. The `Options::observer` or `ComplexOptions::complex_observer` callback provides safe access to the state during a sweep. Check `result.stopped` and use the restart checkpoint for partial-sweep continuation. See [research_example.cpp](../example/research_example.cpp).

### Disk-backed environments

For large calculations, enable disk-backed environments with `opts.disk_environments = true` (also available in `ComplexOptions`) or `--disk-environments 1` in the CLI. The default scratch path is `/tmp`, and `environment_disk_path` or `--environment-disk-path` can select node-local storage. Each internal cut uses a reusable file slot. The active environments stay in RAM, with asynchronous read-ahead and write-back by default. The solver cleans up its scratch directory on normal return and handled errors or interruptions. Forced process termination can leave scratch files for later cleanup.

Set `environment_cache_bytes` to retain additional inactive environments in RAM (0 uses only the required working window). By default the disk allocation limit is 80% of initially available space. A positive `environment_disk_limit_bytes` sets a smaller limit when needed. The CLI equivalents are `--environment-cache-bytes` and `--environment-disk-limit-bytes`. The `disk_profile` result reports read/write bytes, peak file allocation, and I/O waiting time. Keep restart checkpoints in persistent storage so environments can be rebuilt after job resubmission.
