# User guide

The following pages describe the research interface of AIforDMRG. Begin with [Installation](installation.md) and [Getting started](getting-started.md) if you are new to the library.

## Local operators and conventions

[Hamiltonians and symmetries](models.md) covers site types, conserved quantities, bond dimension conventions, fermionic signs and registered local matrices.

## Complex Hamiltonians

[Complex128 calculations](complex.md) explains complex Hamiltonians, MPS types and measurements.

## Choose an initial MPS

[Initial MPS](initial-states.md) explains random, product and SU(2)-coupled states and warm starts.

## Sweep schedules

[Sweep controls](sweeps.md) describes the two-site and post-expansion algorithms, convergence, threading, sweep schedules and live progress.

## Observe a running calculation

[Observers](observers.md) explains custom callbacks for intermediate measurements, checkpoints and stopping criteria.

## Measure observables

[Observables and measurements](observables.md) covers expectation values, correlations, entanglement and energy variance.

## Save and resume long calculations

[Checkpoints and continuation](checkpoints.md) describes restarting calculations and saving wavefunctions.

## Disk-backed environments

[Disk-backed environments](disk.md) explains local scratch storage and memory limits.

For signatures and common data structures, see the [C++ API reference](reference.md).
