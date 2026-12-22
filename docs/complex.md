# Complex Hamiltonians

Complex128 is available through the C++ API using `ComplexOpSum` for complex coefficients and local matrices. The standalone Hubbard CLI uses real FP64 arithmetic. For example, a Peierls hopping term uses `std::polar(t, phi)` in one direction and its complex conjugate in the reverse direction. Both spin components can have the same phase to preserve SU(2). See [complex_example.cpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/example/complex_example.cpp) for a complete Hubbard ring with flux.

Use `random_complex_mps` or `product_complex_mps` for the initial state, and call `dmrg` with the same symmetry selections and numerical sweep controls. `ComplexOptions` also provides `complex_observer` for complex MPS callbacks. `save_state` is overloaded for complex states, and `load_complex_state` loads complex files or promotes existing real MPS files. Overlaps, amplitudes and general expectation values return `std::complex<double>`. Energies, truncation weights and entropies are real.

For complex calculations, use the automatic contraction strategy and SVD selection. Two-site updates support Hermitian Gram decomposition with direct complex SVD fallback. Post-expansion uses complex SVD and matrix-free randomized products. The randomized expansion approach is described by Ian P. McCulloch and Jesse J. Osborne (2024). [arXiv:2403.00562](https://arxiv.org/abs/2403.00562).

Use the [checkpoint options](checkpoints.md#checkpoint-options) for complex restart files. The [observer interface](observers.md) supports measurements during the optimization, and [Observables and measurements](observables.md#complex-calculations) includes complex expectation values.

## Real Hamiltonian with a complex MPS

An existing real `OpSum` can be used with a complex MPS. Construct `ComplexOpSum(H)` explicitly to select the complex solver overload.

```cpp
// H is a real OpSum on electron sites, with N electrons in the target sector.
auto psi0 = random_complex_mps(H.sites, ChargeSpinSU2{N, 0}, 16, 123);
ComplexOptions opts;
opts.cap = 300;
opts.fixed_krylov = 5;
auto result = dmrg(ComplexOpSum(H), std::move(psi0), opts);
```

The physical Hamiltonian remains real. The current complex contraction implementation stores the transition weights as Complex128 with zero imaginary part and skips construction of the imaginary MPO component. The MPS, projected environments and contraction operations use Complex128.
