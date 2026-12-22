# Observers

An observer is a user-defined C++ callback which the DMRG solver invokes at safe local-update boundaries and after each complete sweep. Use it to access the current MPS, collect physical observables, print progress, and request checkpointing or termination. Set `Options::observer` before `dmrg`.

## Access the current state and progress

The following example prints the sweep and local site while traversing the chain, and the total energy when the sweep is complete.

```cpp
opts.observer = [](const ObserverEvent& event) {
    if (event.sweep_complete) {
        std::cout << "sweep=" << event.sweep.index
                  << " E=" << event.sweep.energy
                  << " seconds=" << event.sweep.timing.seconds << '\n';
    } else {
        std::cerr << "sweep=" << event.sweep.index
                  << " site=" << event.site
                  << " center=" << event.center
                  << " direction=" << (event.forward ? "right" : "left")
                  << '\n';
    }
    return ObserverDecision{};
};
```

| `ObserverEvent` field | C++ type | Description |
|---|---|---|
| `state` | `const State&` | Read-only MPS in its current mixed-canonical gauge |
| `sweep` | `const Sweep&` | Current `Sweep` record, including 1-based index, local residuals and timing |
| `site` | `int` | Zero-based index of the last local update during a sweep |
| `center` | `int` | Current orthogonality center, including during a partial sweep |
| `forward` | `bool` | True while sweeping from left to right |
| `sweep_complete` | `bool` | True after the complete left-right-left sweep |

Use the completed-sweep event for final sweep energies and dimension records. During an intermediate update use the current state and center to evaluate observables. The event holds references to solver-owned data, so use them inside the callback or copy the values you wish to retain.

## Measure physical observables during DMRG

You can use the full [measurement API](observables.md) on the state exposed by the observer. For example, in an electron model measure the double occupation of a selected site and the half-chain entanglement entropy every complete sweep.

```cpp
OpSum doublon(H.sites);
doublon.add(1.0, double_occ(H.sites.count / 2));
const int cut = H.sites.count / 2;

opts.observer = [&doublon, cut, threads = opts.threads](const ObserverEvent& e) {
    if (e.sweep_complete) {
        MeasurementOptions m{.threads = threads, .center = e.center};
        const Real d = expectation(e.state, doublon, m);
        const Real entropy = entanglement_entropy(e.state, cut, m);
        std::cout << e.sweep.index << ' ' << e.sweep.energy
                  << ' ' << d << ' ' << entropy << '\n';
    }
    return ObserverDecision{};
};
```

The same functions work at intermediate local updates. Always pass the actual `e.center` in `MeasurementOptions` when exploiting the mixed-canonical form. Use `expectations(e.state, observables, m)` for a batch of correlations with shared contractions. For large systems, measuring a full set of correlations at selected sweeps can reduce the additional computational work.

For a complex Hamiltonian, declare `ComplexOptions`, use the `complex_observer` member, and accept a `const ComplexObserverEvent&` in the callback. Construct observables with `ComplexOpSum`; the measurement calls use the complex MPS overloads.

## Request a checkpoint or stop

An observer returns `ObserverDecision`, with two boolean fields.

| Return value | Action |
|---|---|
| `ObserverDecision{}` | Continue the sweep |
| `ObserverDecision{.checkpoint = true}` | Write a restart checkpoint at this boundary, then continue |
| `ObserverDecision{.stop = true}` | Stop safely and write the checkpoint if a path is configured |

For example, to save at selected completed sweeps and request a stop when sweep five is reached:

```cpp
opts.checkpoint = "runs/chain/state.restart";
opts.observer = [](const ObserverEvent& e) {
    ObserverDecision decision;
    if (e.sweep_complete) {
        decision.checkpoint = (e.sweep.index % 2 == 0);
        decision.stop = (e.sweep.index == 5);
    }
    return decision;
};
```

Choose a checkpoint path before requesting checkpoint writes, and create its parent directory. After a handled stop, check `result.stopped`, set `opts.resume`, and invoke `dmrg(H, symmetry, opts)` to resume. When continuing, replace or adjust the observer's stopping criterion as appropriate. The [checkpoint tutorial](checkpoints.md#custom-c-program) shows the complete setup for a custom C++ executable.

## Handle job signals

The CLI has a predefined signal handler. In a custom C++ calculation, you can implement the same pattern to stop before the scheduler terminates an allocation. Add this definition at file scope (outside `main`).

```cpp
#include <csignal>

volatile std::sig_atomic_t stop_requested = 0;

void request_stop(int) {
    stop_requested = 1;
}
```

Inside `main`, set the checkpoint path and register the handler and the observer before calling `dmrg`.

```cpp
opts.checkpoint = "runs/chain/state.restart";
std::signal(SIGUSR1, request_stop);
std::signal(SIGTERM, request_stop);
std::signal(SIGINT, request_stop);

opts.observer = [](const ObserverEvent&) {
    return ObserverDecision{.stop = (stop_requested != 0)};
};
```

The signal handler sets only a flag. The observer checks that flag at the next safe update, allowing the solver to write the checkpoint and release resources. After `dmrg` returns, use `result.stopped` to decide whether to restart or save the final MPS. A periodic checkpoint and `opts.time_limit_seconds` can be used together with the observer. Allow enough time for the last local update and checkpoint write before the allocation ends.

Combine progress, measurements and stopping logic in the same callback if your calculation needs all three. See [Checkpoints and continuation](checkpoints.md) for further details.
