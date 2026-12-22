# Checkpoints and continuation

Checkpointing is available for any supported Hamiltonian defined through the C++ library, and for the built-in model of the standalone Hubbard executable.

## Choose the file format

| File | Contents | Use |
|---|---|---|
| `state.mps` | Normalized right-canonical wavefunction, with center at site zero | Measurements, warm starts, or optimization with a different Hamiltonian on compatible sites |
| `state.restart` | MPS in its current gauge, Hamiltonian fingerprint, sweep number, next local update, convergence state and random generator state | Continuation of an interrupted DMRG calculation from the saved update |

A restart file can be saved in the middle of a sweep. On continuation, the solver reconstructs the projected environments and resumes from the saved update. The checkpoint is written to a temporary file and then replaces the previous checkpoint. Use persistent storage and a separate output path for the final `.mps` file.

## Custom C++ program

Set checkpointing directly through `Options` when writing your own program. The following complete example defines a half-filled open Hubbard chain with `OpSum` and saves a checkpoint every completed sweep or approximately every 900 seconds, whichever comes first. The optional time limit allows the solver to stop safely before a job allocation expires.

Save the program as `my_model.cpp`.

```cpp
#include "aifordmrg.hpp"
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

using namespace aifordmrg;

int main(int argc, char** argv) {
    constexpr int L = 12;
    OpSum H(electron_sites(L));
    for (int i = 0; i + 1 < L; ++i) {
        for (auto spin : {Up, Down}) {
            H.add(-1.0, cdag(i, spin), c(i + 1, spin));
            H.add(-1.0, cdag(i + 1, spin), c(i, spin));
        }
    }
    for (int i = 0; i < L; ++i) H.add(8.0, nup(i), ndn(i));
    const ChargeSpinSU2 symmetry{L, 0};

    const std::string mode = argc > 1 ? argv[1] : "start";
    if (mode != "start" && mode != "resume") {
        std::cerr << "Usage: my_model [start|resume] [time_limit_seconds]\n";
        return 2;
    }
    std::filesystem::create_directories("runs/chain");

    Options opts;
    opts.cap = 64;
    opts.sweeps = 20;
    opts.threads = 1;
    opts.fixed_krylov = 5;
    opts.verbose = true;
    opts.checkpoint = "runs/chain/state.restart";
    opts.checkpoint_sweeps = 1;
    opts.checkpoint_seconds = 900;
    opts.time_limit_seconds = argc > 2 ? std::stod(argv[2]) : 0;

    Result result;
    if (mode == "resume") {
        // The solver restores the MPS and the saved local-update position.
        opts.resume = opts.checkpoint;
        result = dmrg(H, symmetry, opts);
    } else {
        auto psi0 = random_mps(H.sites, symmetry, 16, 123);
        result = dmrg(H, std::move(psi0), opts);
    }

    if (result.stopped) {
        std::cerr << "Checkpoint saved after " << result.completed_sweeps
                  << " complete sweeps. Resume with my_model resume.\n";
        return 75;
    }
    std::cout << std::setprecision(16) << "Energy: " << result.energy() << '\n';
    save_state("runs/chain/state.mps", result.state);
    return 0;
}
```

Compile against the built static library, from the repository root with the oneAPI environment loaded.

```bash
icpx --gcc-toolchain=/usr -std=c++20 -O3 -march=haswell \
    -fp-model=precise -qopenmp -qmkl=parallel -Isrc \
    my_model.cpp build/native/libaifordmrg.a -lstdc++fs -o build/native/my_model
```

Start a new calculation with `start`. After an interruption or a handled time limit, launch the same executable with `resume`.

```bash
# New calculation, with an optional 110 minute time limit.
build/native/my_model start 6600

# Continue from the existing checkpoint for another allocation.
build/native/my_model resume 6600
```

For a calculation starting from an existing `.mps`, load it with `load_state` and supply it to `dmrg(H, std::move(psi0), opts)`, as described in [Initial MPS](initial-states.md#warm-start). For a `.restart` checkpoint, set `opts.resume` and call `dmrg(H, symmetry, opts)` so the solver can restore its own state.

### Checkpoint options

These fields belong to `Options` and are inherited by `ComplexOptions`.

| Field | C++ type | Default | Description |
|---|---|---|---|
| `checkpoint` | `std::string` | Empty | Path to write the restart file |
| `resume` | `std::string` | Empty | Path to read a previous restart file. When `checkpoint` is empty, future checkpoints use this same path |
| `checkpoint_sweeps` | `int` | 1 | Save every specified number of completed sweeps. Zero disables this periodic trigger |
| `checkpoint_seconds` | `Real` | 0 | Save at the next safe update after the specified number of seconds since the last checkpoint. Zero disables this trigger |
| `time_limit_seconds` | `Real` | 0 | Elapsed-time budget for one solver invocation. A positive value requests a stop at the next safe update. Provide a persistent checkpoint path |

A checkpoint is also saved at normal completion or when a configured observer requests a checkpoint or early stop. `result.stopped` indicates a handled early stop. `result.completed_sweeps` gives the number of completed sweeps across the original and resumed invocations. The application's choice to return exit status 75 in the example indicates that continuation is available.

## What happens after a time limit?

**Every call to `dmrg` starts a new elapsed-time budget.** When a positive `opts.time_limit_seconds` is reached, the solver writes the configured checkpoint at a safe update and returns with `result.stopped` set on a handled early stop. The saved progress is independent of the elapsed-time budget for the next invocation.

For example, the following settings give the resumed solver another 6600 seconds (110 minutes). A zero time limit disables the timer. Allow room in the job allocation for setup, the final local update and the checkpoint write.

```cpp
opts.resume = "runs/chain/state.restart";
opts.checkpoint = opts.resume;
opts.time_limit_seconds = 6600;
auto result = dmrg(H, symmetry, opts);
```

You can repeat this process across several job allocations, using the checkpoint written by the previous invocation. The completed-sweep count and the next local update are restored each time. The saved partial-sweep profiling record may accumulate the work from earlier invocations, while the time-limit timer starts anew.

## Extend an existing calculation

The same Hamiltonian (including the order of its terms), sites and symmetry must be supplied on continuation. Keep the active cap, algorithm and local solver controls consistent when resuming within a sweep. At a completed sweep boundary, the cap and algorithm can be changed. Preserve the active stage of a scheduled calculation and extend its schedule at sweep boundaries as needed.

`opts.resume` is a `std::string` containing the checkpoint path. Assigning this string has no effect on the other `Options` fields. Inside `dmrg`, the solver reads the completed-sweep count and partial-sweep update index from the checkpoint and compares the restored progress against the requested total `opts.sweeps`.

For a calculation with an empty `opts.schedule`, suppose the checkpoint records 20 completed sweeps. The following settings request up to 1000 total sweeps.

```cpp
opts.sweeps = 1000;
opts.resume = "runs/chain/state.restart";
opts.checkpoint = opts.resume;
opts.time_limit_seconds = 6600;
auto result = dmrg(H, symmetry, opts);
```

The value of `opts.sweeps` stays at 1000. The solver continues from sweep 21 and can perform another 980 complete sweeps. If the checkpoint was saved partway through sweep 21, the solver finishes that sweep from the saved local update. `result.completed_sweeps` is the accumulated number of completed sweeps, including the original 20. `result.history` contains the sweeps completed during this invocation.

| Completed sweeps in checkpoint | `opts.sweeps` | Maximum additional completed sweeps |
|---:|---:|---:|
| 20 | 40 | 20 |
| 20 | 1000 | 980 |

Convergence, an observer stop request, or a time limit can end the calculation before this target. The solver also restores the convergence counter. If an earlier run had already converged and you want to force all the requested sweeps, choose a larger `stable_sweeps`, for example `opts.stable_sweeps = 1001` for the target of 1000 sweeps. The sweep target must accommodate the saved progress.

When `opts.schedule` is supplied, the sum of its stage lengths determines the solver's effective total target. Extend the schedule itself to add sweeps. The requested `Options` object is passed by const reference and the solver works with a copy.

## Recover a warm-start MPS from a checkpoint

A `.restart` file may be the only saved output after a time limit. You can resume the same Hamiltonian directly with `opts.resume`. To start a new optimization with different settings or a modified Hamiltonian, first obtain a normalized right-canonical `.mps` file with center zero.

The current `load_state` interface reads the `.mps` format. A restart can contain an intermediate mixed-canonical MPS with the center at an arbitrary site. The following example recovers a warm-start wavefunction by continuing the original Hamiltonian until a complete sweep boundary. `opts` should contain the original calculation's compatible sweep controls. The original checkpoint is kept as input and the recovery writes its own checkpoint.

```cpp
Options recovery = opts;
recovery.resume = "runs/chain/state.restart";
recovery.checkpoint = "runs/chain/recovery.restart";
recovery.import_mps.clear();
recovery.time_limit_seconds = 0;  // Or supply a new budget for recovery.
recovery.observer = [](const ObserverEvent& e) {
    return ObserverDecision{.stop = e.sweep_complete};
};

auto recovered = dmrg(H, symmetry, recovery);
if (recovered.center == 0) {
    save_state("runs/chain/warm.mps", recovered.state);
}
```

If the original checkpoint already records a converged, completed sweep, the solver can return its restored center-zero state without further sweeps. Otherwise, the observer requests a stop at the next completed sweep. With a time budget enabled, the solver may stop before that boundary; continue recovery from `recovery.restart` until it reaches center zero.

The resulting `.mps` is independent of the saved sweep counter and can be used as the initial state for a fresh calculation. For example, after defining `new_H` on compatible sites and in the same symmetry sector,

```cpp
auto initial = load_state("runs/chain/warm.mps");
Options fresh;
fresh.cap = 128;
fresh.sweeps = 20;
fresh.fixed_krylov = 5;
fresh.checkpoint = "runs/chain/new_model.restart";
auto result = dmrg(new_H, std::move(initial), fresh);
```

The new optimization starts its sweep numbering at one. For future calculations that need both file types, an observer can call `save_state` at each selected completed-sweep event in addition to the periodic restart checkpoint. A saved `.mps` supports both a fresh optimization and independent observables without recovering the original checkpoint.

For Complex128, replace `Options` with `ComplexOptions`, use `complex_observer` with `ComplexObserverEvent`, and read the warm-start file with `load_complex_state`.

### Respond to job signals and user-defined stopping criteria

Register `Options::observer` when a custom program needs to stop on a signal, save on a selected sweep, or decide convergence from a physical observable. The built-in Hubbard executable installs handlers for SIGUSR1, SIGTERM and SIGINT. A custom executable can register its own signal handlers and communicate the stop request to the observer; see the complete pattern in [Observers](observers.md#handle-job-signals).

For complex calculations, use `ComplexOptions`, `ComplexOpSum`, `ComplexState` and the complex `dmrg` overload. The same checkpoint fields apply, and a resumed call takes the symmetry sector. For custom callbacks use `ComplexOptions::complex_observer` and `ComplexObserverEvent`.

## Standalone Hubbard CLI

For the built-in executable, the corresponding command-line flags are `--checkpoint FILE`, `--checkpoint-sweeps N`, `--checkpoint-seconds SECONDS`, `--resume FILE` and `--time-limit-seconds SECONDS`.

The following example extends the Hubbard cylinder in [Getting started](getting-started.md#run-a-hubbard-cylinder) to 40 total sweeps.

```bash
build/native/dmrg hubbard \
    --length 8 --width 4 --periodic 1 --t 1 --U 8 --N 28 \
    --mode chargesu2 --twoS 0 --cap 256 --sweeps 40 --threads 8 \
    --fixed-krylov 5 --energy-tol 1e-7 --stable-sweeps 41 \
    --resume runs/hubbard/state.restart --checkpoint-seconds 900 \
    --save-state runs/hubbard/state.mps > runs/hubbard/continued.jsonl
```

The [resumable job launcher](https://github.com/liuzhaochen/AIforDMRG/blob/main/scripts/run_resumable.sh) wraps the standalone CLI, automatically uses an existing checkpoint and keeps separate attempt logs. The CLI returns exit status 75 on a handled early stop.

See [disk-backed environments](disk.md) for reducing RAM usage during a long calculation.
