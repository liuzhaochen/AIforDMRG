# *AIforDMRG* { .project-title }

**<em class="project-name">AIforDMRG</em> (AI for Density Matrix Renormalization Group)** is a scientific computing library built from scratch by AI agents under human scientific direction.

[Installation](installation.md) · [Getting started](getting-started.md) · [Performance measurements](benchmarks.md)

## Why *AIforDMRG*{ .project-name }?

The project began with the following prompt to an AI agent.

> You are responsible for the physics, implementation and performance experiments. Build and run a complete DMRG solver from scratch. Optimize for the shortest verified time to a converged ground state on the available CPU. Give **zero weight to human readability of the performance-critical code**. Deliver working code, tests, raw timings and a reproducible winning executable or build recipe.

*AIforDMRG*{ .project-name } has two goals.

1. **Build the fastest general-purpose single-node CPU DMRG library for scientific research**, pushing toward the performance limits of the hardware.
2. **Establish a way for AI to autonomously develop, validate, optimize and maintain scientific software.** Human researchers define the scientific objectives and numerical acceptance criteria. AI agents take responsibility for the implementation, experimentation and optimization.

The experiment explores what becomes possible when AI has complete freedom over the implementation and can systematically evaluate algorithms and low-level optimizations without the constraints of human code readability.

The original design principles guide development.

- **Unrestricted implementation.** AI has 100% freedom over the internal representations of MPS and MPO, symmetry reduction, contraction strategies, local eigensolvers, truncation, memory layout and parallel execution. It can replace vendor math-library kernels, fuse operations across library boundaries, and use SIMD intrinsics, compiler IR, assembly or even machine code. The many-body solver is implemented independently from scratch.
- **Verified physics and measured performance.** Independent exact-diagonalization tests establish physical and numerical correctness. A strong native baseline, optimized execution paths and external DMRG libraries provide comparison points. The objective is the shortest end-to-end time to a specified physical accuracy in double precision. Actual sweep timings, memory use, CPU throughput and bandwidth guide optimization toward the machine's limits.
- **General scientific use.** A compact, readable `OpSum`-style C++ interface accepts custom Hamiltonians on arbitrary graphs with ordered local operator products. Compatible symmetry representations share the same model definition. The solver must support new physical models without changes to its internals.

The implementation may be highly specialized. The evidence for its correctness and speed must be easy to verify.

## Library capabilities

The solver is native C++20 and supports five symmetry modes for spin and electron models, including genuine reduced non-Abelian SU(2), FP64 and Complex128 arithmetic, two-site DMRG, single-site RSVD post-expansion, and asynchronous disk-backed environments. Hamiltonians are defined with `OpSum` or `ComplexOpSum`, with automatic fermionic signs and selection of contraction and decomposition strategies.

## AI Usage

*AIforDMRG*{ .project-name } has been developed using Codex with the following AI model configurations.

- **6.3-Astra** (`xhigh` reasoning effort)
- **6.2-Sol** (`xhigh` reasoning effort)

AI agents carry out algorithm design, implementation, numerical validation, profiling, benchmarking and iterative performance optimization under human scientific direction.

## Citation

If you use this software in your research, please cite the following entry.

```bibtex
@software{liu2026aifordmrg,
  author = {Liu, Zhaochen},
  title = {AIforDMRG: An AI-Developed High-Performance Density Matrix Renormalization Group Library},
  year = {2026},
  url = {https://github.com/liuzhaochen/AIforDMRG}
}
```

*AIforDMRG*{ .project-name } is licensed under [Apache-2.0](https://github.com/liuzhaochen/AIforDMRG/blob/main/LICENSE).
