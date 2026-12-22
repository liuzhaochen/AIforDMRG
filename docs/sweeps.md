# Sweep controls

## Numerical options

Set `Options` before calling `dmrg`. `ComplexOptions` inherits these controls. The defaults are listed below.

| Option | C++ type | Default | Meaning |
|---|---|---:|---|
| `cap` | `int` | 128 | Maximum retained bond dimension in the chosen symmetry representation |
| `sweeps` | `int` | 6 | Total target number of completed sweeps (both directions), including checkpointed sweeps, without an explicit schedule |
| `algorithm` | `std::string` | `"two-site"` | Two-site updates or `"post-expansion"` for single-site RSVD expansion |
| `fixed_krylov` | `int` | 0 | A positive value sets the maximum fixed local Krylov dimension |
| `krylov` | `int` | 40 | Maximum Krylov subspace dimension for the residual-controlled solver |
| `max_matvec` | `int` | 1000 | Local matrix-vector application budget for the residual-controlled solver |
| `local_tol` | `Real` | `2e-12` | Local eigensolver residual tolerance |
| `energy_tol` | `Real` | `1e-11` | Energy change per site required for sweep convergence |
| `stable_sweeps` | `int` | 2 | Consecutive qualifying sweeps for early stopping |
| `truncation_cutoff` | `Real` | 0 | Relative discarded squared Schmidt weight target when positive, subject to the hard cap |
| `expansion_fraction` | `Real` | 0.1 | Fraction of the bond cap available for post-expansion |
| `expansion_alpha` | `Real` | 0.02 | Post-expansion mixing control |
| `seed` | `uint64_t` | 2026 | Random seed for solver operations and automatic initial states |
| `threads` | `int` | 1 | CPU thread budget |
| `blas_threads` | `int` | 0 | Automatic BLAS thread selection. Set a positive value to override it |
| `verbose` | `bool` | `false` | Print progress to standard error |

A small `fixed_krylov`, such as 3 or 5, limits the local solver work during each update. With `fixed_krylov=0`, the local solver uses the residual tolerance and may restart its subspace. At the end of a sweep the energy convergence criterion is

$$
\frac{|E_k-E_{k-1}|}{L}<\texttt{energy\_tol}.
$$

In residual-controlled mode the sweep's maximum local residual must also be at most four times `local_tol`. Early stopping applies in the final stage of a sweep schedule. Increase `stable_sweeps` if you need more completed sweeps for convergence checks or timing.

On restart, `sweeps` remains the requested total target. A checkpoint restores the progress counter inside `dmrg`; see [Extend an existing calculation](checkpoints.md#extend-an-existing-calculation). With an explicit schedule, the sum of its stage lengths determines the total target.

The cap is an upper bound. The actual dimension can be smaller near the ends of the chain, because of symmetry restrictions or after truncation. For SU(2), the cap counts [multiplets](models.md#choose-the-physical-sites-and-quantum-numbers).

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

## Live progress and timing

Enable live sweep output before calling the solver.

```cpp
opts.verbose = true;
auto result = dmrg(H, std::move(psi0), opts);
```

The real solver reports the sweep index, energy, maximum local residual, maximum discarded weight, bond dimension and elapsed seconds. The command-line executable also writes JSON Lines diagnostics to standard output after the calculation. The live progress stays visible when standard output is redirected to a file.

Read the detailed records after the calculation.

```cpp
for (const auto& sweep : result.history) {
    std::cout << sweep.index << " " << sweep.energy << " "
              << sweep.center_states << " " << sweep.center_full_dimension
              << " " << sweep.timing.seconds << '\n';
}
```

| `Sweep` field | C++ type | Meaning |
|---|---|---|
| `energy` | `Real` | Sweep energy |
| `residual` | `Real` | Maximum local eigenproblem residual during the sweep |
| `discarded` | `Real` | Maximum discarded weight from local truncations |
| `states` | `int` | Maximum recorded bond dimension |
| `center_states` | `int` | Dimension of the central bond after the sweep |
| `full_dimension` | `int` | Maximum recorded full magnetic dimension |
| `center_full_dimension` | `int` | Full magnetic dimension of the central bond after the sweep |
| `full_bonds` | `int` | Number of internal bonds at the cap after the sweep |
| `timing.seconds` | `double` | Elapsed time recorded by the sweep |
| `timing.calls` | `uint64_t` | Local Hamiltonian-vector application count |

A complete sweep covers both traversal directions. Sweep timings include the local optimization, tensor decomposition and environment updates. The real solver includes initial environment construction in the first sweep of a stage that builds its environment. To measure total elapsed time, including setup and finalization, time the full `dmrg` call using `std::chrono::steady_clock` (include `<chrono>`).

```cpp
const auto start = std::chrono::steady_clock::now();
auto result = dmrg(H, std::move(psi0), opts);
const double elapsed = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - start).count();
std::cout << "DMRG time: " << elapsed << " s\n";
```

To observe individual updates, register an observer. The callback receives the current state, local site, center and direction. Keep it lightweight for production runs.

```cpp
opts.observer = [](const ObserverEvent& event) {
    if (!event.sweep_complete) {
        std::cerr << "site=" << event.site
                  << " direction=" << (event.forward ? "right" : "left")
                  << '\n';
    }
    return ObserverDecision{};
};
```

For complex states use `ComplexOptions::complex_observer` and `ComplexObserverEvent`. See [Observers](observers.md) for callbacks that measure physical quantities, save checkpoints and handle early stopping.

## CPU resources

A DMRG run uses one compute node. Match `opts.threads` (or `--threads`) to your allocated CPU budget. For example, a Slurm job using eight allocated CPUs can request `--nodes=1 --ntasks=1 --cpus-per-task=8` and start the executable with `srun`.

The time spent in local contractions and factorizations depends on the block sizes and available parallelism. Small symmetry blocks can favor fewer CPU threads. Measure a few full sweeps at the intended bond dimension when selecting a thread count for a large calculation. By default the solver automatically selects its contraction and matrix-decomposition strategies.
