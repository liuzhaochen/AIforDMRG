# Benchmarks

[RESULTS.md](RESULTS.md) reports preliminary timings for the configurations measured during development. The [machine-readable measurement data](data/two_site_results.json) include individual sweep times, actual dimensions, energy and recorded solver-work counters. These measurements provide reference points for further optimization. We welcome suggestions for improved configurations of any participating library.

## Measurement protocol

- Start with a small-cap smoke test (for example, cap 64) to check that the imported states have matching energies, norms and dimensions. Use a common physical Hamiltonian and identical warm MPS within each comparison. Before collecting timings, verify that both the actual central and maximum bond dimensions equal the target cap.
- Keep the precision, CPU allocation, requested cap, sweep count and local Krylov limit fixed. Record the actual local operator applications, energy and dimensions. Local stopping and truncation can differ between packages.
- Warm up Julia before formal timing. Record GC and residual compilation separately and retain GC in the reported sweep times.
- Run each package separately within the same CPU allocation. Save the command, version, library/thread configuration and logs. The warm states used in the measurements are retained by the maintainers. Newly generated warm states can have different sector distributions and timings.

A cap64 compatibility check of the shipped adapters on four physical cores verified common initial energies across all five external libraries (spread below `5e-14`), successful complete sweeps in all six libraries and actual maximum dimension 64. The final energies differed by less than `8e-7` for that fixed-work check. The check validates the import and execution protocol on a small case.

## Native warm state and comparison

Build the library as described in the [main README](../README.md). The following uses an 8×4 Hubbard cylinder with 28 electrons, U/t=8 and 16 physical cores. Replace `CPU_LIST` with the corresponding CPUs available in your allocation.

```bash
mkdir -p runs/benchmark
CPU_LIST=0-15
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE

taskset -c "$CPU_LIST" build/native/dmrg hubbard \
    --length 8 --width 4 --periodic 1 --N 28 --mode chargesz --sz 0 --U 8 --t 1 \
    --cap 1024 --sweeps 12 --stable-sweeps 13 --threads 16 --fixed-krylov 5 \
    --local-tol 1e-9 --energy-tol 1e-12 --diagnostics 0 \
    --save-state runs/benchmark/warm.mps > runs/benchmark/warm.jsonl
```

Inspect `center_states` and `max_states` in the final sweep record. Both must equal 1024 before timing. If necessary, continue from the saved MPS using `--import-mps` and additional sweeps. Retain the same warm file for every measured run. The following settings match the three-sweep local workload used for the current native timings.

```bash
taskset -c "$CPU_LIST" build/native/dmrg hubbard \
    --length 8 --width 4 --periodic 1 --N 28 --mode chargesz --sz 0 --U 8 --t 1 \
    --cap 1024 --sweeps 3 --stable-sweeps 4 --threads 16 --fixed-krylov 5 \
    --algorithm two-site --path auto --svd auto --environment auto \
    --fixed-solver auto --local-tol 1e-9 --energy-tol 1e-12 \
    --initial-noise 0 --diagnostics 0 --import-mps runs/benchmark/warm.mps \
    > runs/benchmark/native.jsonl
```

Change the symmetry to `chargesu2` and use `--twoS 0` instead of `--sz 0` to benchmark reduced multiplets. The native [cylinder driver](native/benchmark_cylinder.sh) automates warmup and measurement at larger caps. Set `DMRG_BUILD_DIR` if using a build other than `build/native`.

For an independent native baseline and optimized-path comparison, use [compare.sh](native/compare.sh). The following command builds the solver, runs the verification suite, compares full solver runs and replays captured local operators.

```bash
DMRG_CPU_LIST="$CPU_LIST" bash benchmark/native/compare.sh paired-native 64 16 2
```

Other native drivers cover SVD, contraction replay, environment memory, measurement and restart. The `kernels/` and `analysis/` directories contain microbenchmarks and analysis tools.

## Block2, ITensorMPS.jl, MPSKit and DMRGKit

The [external drivers](sota/) accept native real MPS interchange files. Install each external package and its dependencies in a dedicated environment. The configurations reported in the results used Block2 0.5.4, Julia 1.13.5, ITensors 0.9.34, ITensorMPS 0.4.4, MPSKit 0.14.2, TensorKit 0.17.5, MPSKitModels 0.4.8, KrylovKit 0.10.4 and MKL.jl 0.9.1. The Python driver also requires NumPy. The Julia drivers require JSON3 and the respective tensor-network packages listed in their `using` statements.

The Julia drivers take positional arguments `CHECKPOINT CAP SWEEPS LENGTH WIDTH KRYLOV BLAS_THREADS`. The following commands assume the corresponding dependencies are installed. Add `--project=PATH` to Julia to select your benchmark environment.

```bash
taskset -c "$CPU_LIST" python3 benchmark/sota/block2_driver.py runs/benchmark/warm.mps \
    --length 8 --width 4 --cap 1024 --sweeps 3 --krylov 5 \
    --threads 16 --blas-threads 1 --tol 1e-9 --dav-type NoPrecond \
    --decomp-type DensityMatrix --cutoff 1e-20 --scratch runs/benchmark/block2-scratch \
    > runs/benchmark/block2.log

BENCH_CONFIGS=block:1 BENCH_MKL_THREADS=1 BENCH_STRIDED_THREADS=1 BENCH_SPLITBLOCKS=1 \
    taskset -c "$CPU_LIST" julia -t 16 benchmark/sota/repeat_itensor.jl \
    runs/benchmark/warm.mps 1024 3 8 4 5 1 > runs/benchmark/itensor-julia.log

BENCH_CONFIGS=2:8 taskset -c "$CPU_LIST" julia -t 16 benchmark/sota/repeat_mpskit.jl \
    runs/benchmark/warm.mps 1024 3 8 4 5 8 > runs/benchmark/mpskit.log
```

The ITensorMPS driver uses an Abelian MPS. Its default MPO construction here uses the grouped QN representation reported in the main results table. Set `BENCH_SPLITBLOCKS=explicit` to test the explicitly split MPO representation, and `BENCH_CONFIGS=blas:16 BENCH_MKL_THREADS=16` to explore a BLAS-threaded configuration. The driver reports the actual thread and MPO settings. ITensor also provides its own [benchmark suite](https://github.com/ITensor/ITensorBenchmarks.jl).

Block2 and MPSKit support the reduced SU(2) comparisons through the interchange importers. DMRGKit 0.1.0 requires a separately available installation of that package. Its driver uses `ProjMPO(H; factorize=false)` and the measured configurations were `2:8` for ChargeSz and `16:1` for ChargeSU2.

```bash
BENCH_CONFIGS=2:8 taskset -c "$CPU_LIST" julia -t 16 benchmark/sota/dmrgkit_driver.jl \
    runs/benchmark/warm.mps 1024 3 8 4 5 8 > runs/benchmark/dmrgkit.log
```

The external logs contain both library diagnostic text and JSON records. Use the `input` record to check initial energy, norm and dimensions. To extract the reported full-sweep timings, sum successive pairs of Block2 `Time sweep` half-sweep times, use ITensorMPS `After sweep` and DMRGKit `Sweep` times from the formal run after warmup, and use MPSKit's per-sweep finalize callback intervals for multi-sweep measurements. Read the final `summary` record for the total DMRG call, final energy and dimensions, and Julia's GC and compile times where available. Take the median of the selected full-sweep timings. The JSON dataset records these timing sources and available numerical diagnostics.

## ITensor C++

Build the [ITensor C++ adapter](itensor/) against ITensor v3.2.0. It uses Git and Make to build the external library with the oneAPI toolchain. The following command reuses the ChargeSz MPS from the other comparisons.

```bash
bash benchmark/itensor/build.sh
taskset -c "$CPU_LIST" build/itensor-benchmark-v320/dmrg runs/benchmark/warm.mps \
    8 4 1 28 0 1024 3 4 16 1 0 1e-9 > runs/benchmark/itensor-cpp.jsonl
```

The positional arguments following the MPS file are `LX LY periodic N twoSz cap sweeps niter omp_threads mkl_threads energy_tol errgoal`. Here `niter=4` corresponds to a maximum local Davidson subspace dimension of five, with 16 OpenMP threads, one MKL thread and energy-based early stopping disabled. For a SpinSz MPS, use `N=0` and append `spin-j1j2`. Inspect the `input` record for the initial energy, norm and actual dimensions, then take the median of the `seconds` fields in the complete `sweep` records. The adapter reports the extra energy and norm validation cost separately as `measure_seconds`.

The C++ [run script](itensor/run.sh) also supports native warm-state generation and recording execution metadata.

## Disk-backed environments

Use the same full-cap warm state, solver and thread allocation for each storage mode. For example, append `--algorithm post-expansion` to a matching native run, and compare the RAM configuration without disk options with the following disk configurations.

- Synchronous storage adds `--disk-environments 1 --environment-disk-async 0 --memory-profile 1`.
- Asynchronous storage adds `--disk-environments 1 --environment-disk-async 1 --memory-profile 1`.

Use real node-local disk storage and set `--environment-disk-path` if `/tmp` is not the appropriate mount. The disk profile records read/write bytes, peak allocation and I/O waiting time. For the complex Hubbard flux case, compile [environment_disk.cpp](native/environment_disk.cpp) against the native library and pass a full-cap 8×4 electron MPS. The program documents its arguments when called without parameters. The `ram`, `sync` and `async` modes select the corresponding storage variants.
