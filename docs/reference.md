# C++ API reference

Include `aifordmrg.hpp` from a source checkout, or `<aifordmrg/aifordmrg.hpp>` from an installation. The public interfaces described here are in the `aifordmrg` namespace. The declarations below show the argument types, return types and default values of the principal research interfaces.

## Fundamental types

```cpp
using Real = double;
using Complex = std::complex<double>;

struct Q { int n = 0, z = 0; };
enum class SiteKind { Electron, SpinHalf };
struct Sites { SiteKind kind; int count; };
enum Spin { Up, Down };
```

`Q` represents a symmetry sector label. Its `n` component is the charge and `z` represents a doubled spin projection or doubled total spin, depending on the symmetry mode. `ArrayView<const T>` is a borrowed view of a contiguous array of `T`. A `std::vector<T>` can be passed directly to a function taking this view. For an existing array, construct `ArrayView<const T>{data, count}`.

## Models

### Sites and symmetry sectors

```cpp
Sites electron_sites(int L);
Sites spin_half_sites(int L);

struct ChargeSz      { int N = 0, twoSz = 0; };
struct Charge        { int N = 0; };
struct ChargeSpinSU2 { int N = 0, twoS = 0; };
struct SpinSz        { int twoSz = 0; };
struct SpinSU2       { int twoS = 0; };

enum class Mode { ChargeSz, Charge, SpinSz, ChargeSpinSU2, SpinSU2 };
struct Sector { Mode mode; Q target; };

Sector sector(ChargeSz q);
Sector sector(Charge q);
Sector sector(ChargeSpinSU2 q);
Sector sector(SpinSz q);
Sector sector(SpinSU2 q);
```

`L` is the number of sites, `N` is the total electron number, `twoSz` is $2S_z$, and `twoS` is $2S$. The template overloads of MPS constructors and `dmrg` accept these symmetry types directly, calling `sector` internally. See [Hamiltonians and symmetries](models.md) for the conserved quantities and the SU(2) dimension convention.

### Local operators and matrices

```cpp
LocalOp Id(int i);
LocalOp c(int i, Spin s);
LocalOp cdag(int i, Spin s);
LocalOp n(int i);
LocalOp nup(int i);
LocalOp ndn(int i);
LocalOp double_occ(int i);
LocalOp Sz(int i);
LocalOp Sp(int i);
LocalOp Sm(int i);

LocalOp local_matrix(int i, Mat matrix,
                     bool odd = false, std::string name = "custom");
ComplexLocalOp local_matrix(int i, ComplexMat matrix,
                            bool odd = false, std::string name = "custom");
```

`i` is a zero-based site index. `Mat(int rows, int cols)` and `ComplexMat(int rows, int cols)` construct zero-initialized real or complex matrices. Both support `matrix(i, j)` for reading or writing a matrix element. The `odd` flag on registered electron operators denotes fermionic parity. The ordered products passed to an operator sum act from right to left.

### Operator sums

Construct `OpSum` with a `Sites` object. Its relevant constructor and member functions are

```cpp
explicit OpSum(Sites sites);

template<class... Ops>
void add(Real coefficient, Ops&&... ops);

void add_product(Real coefficient, std::vector<LocalOp> ops);
```

For `ComplexOpSum`, the corresponding declarations are

```cpp
explicit ComplexOpSum(Sites sites);
ComplexOpSum(const OpSum& real_model);

template<class... Ops>
void add(Complex coefficient, Ops&&... ops);

void add_product(Complex coefficient, std::vector<ComplexLocalOp> ops);
```

The built-in real local operators can be supplied to either `add` interface. `ComplexOpSum(const OpSum&)` promotes a real Hamiltonian to the complex solver with zero imaginary coefficients. See [Complex Hamiltonians](complex.md#real-hamiltonian-with-a-complex-mps).

### Hubbard and geometry helpers

```cpp
struct Bond { int i, j; Real t = 1, V = 0; };

std::vector<Bond> cylinder_bonds(int length, int width, bool periodic);
OpSum hubbard(int L, ArrayView<const Bond> bonds,
              ArrayView<const Real> U, ArrayView<const Real> mu);
```

`U` and `mu` contain one value per site. The full declarations are in [model.hpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/src/model.hpp), [complex.hpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/src/complex.hpp) and [examples.hpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/src/examples.hpp).

## MPS and DMRG

### Real FP64

```cpp
State random_mps(Sites sites, Sector sym, int cap = 1, uint64_t seed = 2026);
State product_mps(Sites sites, Sector sym,
                  ArrayView<const int> physical,
                  ArrayView<const int> bond_twoS = {});

Result dmrg(const OpSum& model, Sector sym, const Options& options = {});
Result dmrg(const OpSum& model, State initial, const Options& options = {});

void normalize_mps(State& psi, const MeasurementOptions& options = {});
void save_state(const std::filesystem::path& path, const State& psi);
State load_state(const std::filesystem::path& path);
```

`physical` supplies one local state index per site. In SU(2) mode `bond_twoS` optionally specifies the intermediate spin fusion path. The constructors and sector-based `dmrg` also accept the typed symmetry objects listed in [Sites and symmetry sectors](#sites-and-symmetry-sectors).

When passing a wavefunction as `State initial` to `dmrg`, use `std::move(psi0)` if you wish to transfer ownership. The state must be normalized and right-canonical with center zero. The same canonical form is required by `save_state`.

### Complex128

```cpp
ComplexState to_complex(const State& psi);
ComplexState random_complex_mps(Sites sites, Sector sym,
                               int cap = 1, uint64_t seed = 2026);
ComplexState product_complex_mps(Sites sites, Sector sym,
                                ArrayView<const int> physical,
                                ArrayView<const int> bond_twoS = {});

ComplexResult dmrg(const ComplexOpSum& model, Sector sym,
                   const ComplexOptions& options = {});
ComplexResult dmrg(const ComplexOpSum& model, ComplexState initial,
                   const ComplexOptions& options = {});

void normalize_mps(ComplexState& psi, const MeasurementOptions& options = {});
void save_state(const std::filesystem::path& path, const ComplexState& psi);
ComplexState load_complex_state(const std::filesystem::path& path);
```

`ComplexOptions` inherits `Options` and adds `complex_observer`. `load_complex_state` also accepts real `.mps` files and promotes the state. For a real Hamiltonian and complex initial state, explicitly call the complex overload with `ComplexOpSum(H)`.

See [Initial MPS](initial-states.md), [Sweep controls](sweeps.md) and [Checkpoints and continuation](checkpoints.md) for usage. The signatures are in [solver.hpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/src/solver.hpp) and [complex.hpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/src/complex.hpp).

### DMRG initialization and restart

| Call | Initialization |
|---|---|
| `dmrg(H, sym, opts)` | Generates an initial MPS from the sector, or restores a checkpoint if `opts.resume` is set |
| `dmrg(H, std::move(psi0), opts)` | Starts a new optimization from the supplied normalized right-canonical MPS |
| `dmrg(H, sym, opts)` with `opts.import_mps` | Starts a new optimization from a compatible `.mps` file |

For restart, use the sector-based overload with the Hamiltonian that created the restart file. The restart progress is loaded inside `dmrg`. The requested sweep target and per-invocation time limit are supplied by `Options`. See [What happens after a time limit?](checkpoints.md#what-happens-after-a-time-limit) and [Recover a warm-start MPS from a checkpoint](checkpoints.md#recover-a-warm-start-mps-from-a-checkpoint).

### `Result` and `ComplexResult`

| Member | C++ type | Description |
|---|---|---|
| `state` | `State` / `ComplexState` | Optimized MPS or state at a handled early stop |
| `energy() const` | `Real` | Latest completed sweep energy, including the last completed energy from a restart. May be NaN before any completed sweep |
| `history` | `std::vector<Sweep>` | Completed sweep records returned by this invocation |
| `completed_sweeps` | `int` | Completed sweep count, including earlier checkpointed sweeps |
| `converged` | `bool` | Final sweep convergence criterion satisfied |
| `stopped` | `bool` | Calculation stopped at a safe update before normal completion |
| `center` | `int` | Current orthogonality center, zero-based |
| `last_completed_energy` | `Real` | Stored energy of the last completed sweep |
| `disk_profile` | `DiskEnvironmentProfile` | Disk-backed environment I/O and memory statistics |

Inspect individual bonds using `result.state.bonds[bond]`. Both state types expose `std::vector<BlockSpace> bonds`.

```cpp
struct BlockSpace {
    std::vector<Q> labels;
    std::vector<int> dims;
    int dimension() const;
    int full_dimension(Mode mode) const;
    int find(Q q) const;
};
```

`dimension()` counts retained multiplets in SU(2) or ordinary bond states in Abelian modes. `full_dimension(mode)` includes magnetic degeneracies in SU(2). The labels and multiplicities are accessible via `labels` and `dims`. For a real MPS, use `result.state.H.sector.mode` as the mode argument. For a complex MPS, use `result.state.symmetry.mode`.

## Options, stages and sweep records

`Options` controls the algorithm, numerical tolerances, threading, checkpointing and environment storage. `ComplexOptions` derives from `Options` with a complex-state observer callback. The typed option tables are available in [Sweep controls](sweeps.md#numerical-options), [Checkpoint options](checkpoints.md#checkpoint-options) and [Disk-backed environments](disk.md#c-options).

A schedule is stored as `std::vector<SweepStage> Options::schedule`. Its elements have the following fields.

```cpp
struct SweepStage {
    int sweeps = 1;
    std::optional<int> cap, krylov, fixed_krylov;
    std::optional<Real> cutoff, local_tol, expansion_fraction, expansion_alpha;
    std::string algorithm;
};
```

An unset optional field or empty algorithm inherits the corresponding value from `Options`. When a schedule is provided, the sum of its `sweeps` values is the solver's total target. See [Sweep schedules](sweeps.md#sweep-schedules).

Completed `Sweep` records expose the energy, dimensions, truncation diagnostics and timing. For field types and meanings, see [Live progress and timing](sweeps.md#live-progress-and-timing).

## Measurements

### Measurement controls and output types

```cpp
struct MeasurementProfile {
    uint64_t operator_transfers = 0;
    uint64_t shared_transfers = 0;
    uint64_t density_transfers = 0;
    double seconds = 0;
};
struct MeasurementOptions {
    int threads = 1;
    int center = -1;
    bool share_prefix = true;
    MeasurementProfile* profile = nullptr;
};
struct SchmidtValue {
    Q sector;
    Real probability;
    int degeneracy;
};
```

Supply the known orthogonality center from the `Result` or `ObserverEvent`, or use the default `-1` for an unknown center. `cut` is the number of sites to the left of the Schmidt partition. The valid internal cuts are 1 through `L-1`.

### Real MPS

```cpp
Real overlap(const State& bra, const State& ket, int threads = 1);
Real expectation(const State& psi, const OpSum& observable,
                 const MeasurementOptions& options = {});
std::vector<Real> expectations(const State& psi,
                              const std::vector<OpSum>& observables,
                              const MeasurementOptions& options = {});
Real variance(const State& psi, const OpSum& H,
              const MeasurementOptions& options = {});
std::vector<SchmidtValue> schmidt_spectrum(const State& psi, int cut,
                                         const MeasurementOptions& options = {});
Real entanglement_entropy(const State& psi, int cut,
                          const MeasurementOptions& options = {});
```

The `State` member functions for wavefunction amplitudes are

```cpp
Real amplitude(ArrayView<const int> config) const;
Real amplitude(ArrayView<const int> config, int twoM) const;
```

### Complex MPS

```cpp
Complex overlap(const ComplexState& bra, const ComplexState& ket,
                int threads = 1);
Complex expectation(const ComplexState& psi, const ComplexOpSum& observable,
                    const MeasurementOptions& options = {});
std::vector<Complex> expectations(const ComplexState& psi,
                                 const std::vector<ComplexOpSum>& observables,
                                 const MeasurementOptions& options = {});
Real variance(const ComplexState& psi, const ComplexOpSum& H,
              const MeasurementOptions& options = {});
std::vector<SchmidtValue> schmidt_spectrum(const ComplexState& psi, int cut,
                                         const MeasurementOptions& options = {});
Real entanglement_entropy(const ComplexState& psi, int cut,
                          const MeasurementOptions& options = {});
```

The `ComplexState` member functions for amplitudes are

```cpp
Complex amplitude(ArrayView<const int> config) const;
Complex amplitude(ArrayView<const int> config, int twoM) const;
```

For an SU(2) state, `twoM` specifies the doubled magnetic component. See [Observables and measurements](observables.md) for examples, normalized expectations, shared contractions and entanglement conventions.

## Observers

The callback member in `Options` has type

```cpp
std::function<ObserverDecision(const ObserverEvent&)> observer;
```

The callback member in `ComplexOptions` has type

```cpp
std::function<ObserverDecision(const ComplexObserverEvent&)> complex_observer;
```

The event and decision types are

```cpp
struct ObserverEvent {
    const State& state;
    const Sweep& sweep;
    int site, center;
    bool forward, sweep_complete;
};
struct ComplexObserverEvent {
    const ComplexState& state;
    const Sweep& sweep;
    int site, center;
    bool forward, sweep_complete;
};
struct ObserverDecision {
    bool checkpoint = false;
    bool stop = false;
};
```

For a complex DMRG calculation, use `complex_observer` and leave the inherited real `observer` empty. See [Observers](observers.md) for progress reporting, measuring during DMRG, and controlled interruption.
