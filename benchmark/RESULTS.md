# Preliminary DMRG performance measurements

Real FP64, two-site DMRG on a dual-socket Intel Xeon E5-2667 v3 node with 16 physical cores. The Hubbard cylinders use `t=1`, `U=8`, filling 7/8, and the spin cylinders use `J1=1`, `J2=0.4`. All cylinders are open along their length and periodic around their circumference. ChargeSz denotes U(1) × U(1) and ChargeSU2 denotes U(1) × SU(2). SU(2) caps count multiplets. The current native build used Intel oneAPI C++ 2025.1.1 with the compilation flags in [scripts/build.sh](../scripts/build.sh).

## Timings under the tested configurations

**Seconds per complete sweep**, median of the indicated number of sweeps (a single observation when `Sweeps = 1`). The AIforDMRG results in this table use the source in this release. AIforDMRG and ITensor C++ v3.2.0 were measured on 2026-12-22 from the common historical warm states. The remaining columns retain the matching measurements collected on 2026-12-20–21 using Block2 0.5.4, ITensorMPS 0.4.4 (Julia), MPSKit 0.14.2 and DMRGKit 0.1.0. Local Krylov dimension was limited to five (`niter=4` for ITensor C++). A dash indicates a case without a corresponding measurement.

These are preliminary, configuration-specific measurements intended to document and improve AIforDMRG performance. The other libraries provide reference points from the configurations we tested. We explored several threading and truncation settings, and further tuning may change the observed timings. The [recorded measurement data](data/two_site_results.json) contain the sweep samples and available numerical diagnostics for every populated table cell. We welcome corrections and reproducible suggestions for improved configurations.

| Model / cylinder | Symmetry | Cap | Sweeps | AIforDMRG | ITensor C++ | ITensorMPS.jl | Block2 | MPSKit | DMRGKit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubbard 8×4 | ChargeSz | 1024 | 3 | 3.613 | 28.569 | 119.002 | 22.833 | 74.203 | 49.889 |
| Hubbard 8×4 | ChargeSz | 2048 | 3 | 14.840 | 117.021 | 391.753 | 124.360 | 250.695 | — |
| Hubbard 8×4 | ChargeSz | 4096 | 1 | 81.304 | 582.135 | 1410.026 | 558.249 | 1153.20 | — |
| Hubbard 8×4 | ChargeSU2 | 1024 | 3 | 4.296 | — | — | 30.608 | 142.068 | 54.574 |
| Hubbard 8×4 | ChargeSU2 | 2048 | 1 | 21.022 | — | — | 156.537 | 486.60 | — |
| Hubbard 8×4 | ChargeSU2 | 4096 | 1 | 108.148 | — | — | 762.150 | 1753.20 | — |
| J₁–J₂ 8×4 | SpinSz | 1024 | 1 | 4.891 | 18.493 | 63.308 | 12.796 | 25.78 | — |
| J₁–J₂ 8×4 | SpinSU2 | 512 | 1 | 2.175 | — | — | 3.234 | 29.09 | — |
| Hubbard 8×6 | ChargeSz | 2048 | 3 | 34.876 | — | — | — | — | 411.506 |
| Hubbard 8×6 | ChargeSU2 | 2048 | 3 | 52.317 | — | — | — | — | 335.526 |

## Disk-backed environment measurements

The following paired measurements used AMD EPYC 9654 compute nodes with node-local XFS scratch storage. The initial MPS reached the actual target maximum and central bond dimension before each measurement. Each row uses the same warm MPS, a local Krylov dimension of five and the indicated number of allocated logical CPUs. Flux is zero except for the Complex128 row, which uses a transverse Peierls flux of 0.6.

| Hubbard cylinder / algorithm | Symmetry / cap | Logical CPUs | Sweeps | RAM (s/sweep) | Synchronous disk (s/sweep) | Asynchronous disk (s/sweep) | Peak RSS RAM / async (GiB) | Peak disk async (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8×6 / two-site | ChargeSU2 2048 | 16 | 3 | 55.577 | 59.684 | 56.036 | 3.630 / 1.630 | 0.893 |
| 8×6 / post-expansion | ChargeSU2 4096 | 16 | 2 | 53.802 | 63.294 | 54.790 | 7.686 / 3.792 | 2.248 |
| 8×4 / Complex128 post-expansion | ChargeSU2 1024 | 8 | 2 | 13.888 | 16.002 | 14.016 | 0.694 / 0.326 | 0.444 |

The asynchronous implementation reduced process peak RSS by 51–55% and increased average sweep time by 0.8–1.8% in these cases. Real 2048 and Complex128 1024 had identical per-sweep energies and local operator application counts across storage modes. Real 4096 post-expansion had equal local application counts and finite-step energy variations, also observed in repeated RAM runs. Independent contraction and expansion reference tests at cap 512 agreed within numerical precision (maximum error approximately 1.2e-14).

## Measurement notes

- Every measured case began from a common warm MPS whose actual central and maximum bond dimensions equalled the target cap. All measured maximum bond dimensions reached the cap during the recorded sweeps. ITensorMPS ended with central dimension 4095 at cap4096 and 2046 on the third repeated cap2048 sweep. The ITensor C++ cap4096 run used the earlier observer, which recorded the maximum but omitted the final central bond dimension. Its initial central dimension was independently checked from the shared input MPS.
- The table uses a common warm state, target cap, local Krylov limit and sweep count. Local H·V counts, stopping conditions, truncation choices and SU(2) multiplet ordering can differ, producing different finite-sweep energies and sector distributions. Broader performance conclusions require comparisons to a common physical accuracy across models and hardware.
- Full-sweep timings use each solver's reported timing convention. They exclude MPS generation and import; initial environment construction and validation costs can be included differently. Block2 timings sum the two library-reported half-sweeps. ITensorMPS and DMRGKit use internal sweep-log timings. Repeated MPSKit timings use its finalize callback intervals; its single-sweep rows use rounded sweep-log values. ITensor C++ uses the sweep observer and reports extra validation separately. Julia was warmed before formal timing and GC is included. Each single-sweep row has one timing sample.
- The selected Block2 configuration used 16 outer threads and MKL1 with unpreconditioned Davidson, density-matrix decomposition and cutoff `1e-20`. ITensor C++ used 16 OpenMP threads and MKL1. ITensorMPS used block parallelism and single-threaded BLAS and Strided. MPSKit used TensorKit2/BLAS8 in the recorded comparisons. DMRGKit used TensorKit2/BLAS8 for ChargeSz and 16/1 for ChargeSU2 with `factorize=false`.
- A recheck of ITensorMPS on 2026-12-22 confirmed single-threaded BLAS, LAPACK and Strided with block-sparse parallelism. The 16-core ChargeSz cap1024 one-sweep recheck measured 119.417 s using the grouped QN MPO and 99.420 s with explicit `splitblocks(linkinds, H)`, with agreement in energy to numerical precision and 310 H·V calls. The table retains the original grouped-MPO series. In the three-sweep cap1024 Julia measurement the reported DMRG call took 358.325 s, including 86.116 s of GC and zero residual compilation time. These measurements illustrate the sensitivity to implementation and configuration choices. The relative contributions of the different ITensor C++ and ITensorMPS.jl implementations, MPO layouts, memory management and solver behavior have yet to be isolated. For additional context, see [ITensor's own benchmark suite](https://github.com/ITensor/ITensorBenchmarks.jl).
- The external drivers use independently installed packages. The DMRGKit comparison requires a separately available DMRGKit installation. The included drivers reproduce the measurement protocol using freshly generated warm states. The archived historical warm states and full logs remain with the maintainers. Exact timing replication also depends on the state, hardware and software environment.

See [benchmark instructions](README.md) for building the drivers, preparing common warm states and recording new measurements.
