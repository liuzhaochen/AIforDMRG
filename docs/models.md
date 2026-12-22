# Hamiltonians and symmetries

## Choose the physical sites and quantum numbers

| Site type | Symmetry sector | Conserved quantities |
|---|---|---|
| `electron_sites(L)` | `ChargeSz{N, twoSz}` | N, 2Sz |
| `electron_sites(L)` | `Charge{N}` | N |
| `electron_sites(L)` | `ChargeSpinSU2{N, twoS}` | N, 2S |
| `spin_half_sites(L)` | `SpinSz{twoSz}` | 2Sz |
| `spin_half_sites(L)` | `SpinSU2{twoS}` | 2S |

Electron charge $N=N_\uparrow+N_\downarrow$ is the total electron number. The doubled spin projection is $2S_z=N_\uparrow-N_\downarrow$ for electrons, and `twoS` is the integer $2S$. For example, `ChargeSpinSU2{100, 0}` represents 100 electrons in the total-spin singlet sector.

In SU(2) modes, the bond cap counts reduced multiplets. A sector $q$ of spin $j_q$ with multiplicity $d_q$ contributes $d_q$ to the cap and $(2j_q+1)d_q$ to the full magnetic dimension. For a bond with several sectors,

$$
D_{\mathrm{reduced}}=\sum_{q}d_q,\qquad D_{\mathrm{full}}=\sum_q(2j_q+1)d_q.
$$

All five symmetry modes have passed independent exact-diagonalization checks in real FP64 and Complex128 arithmetic.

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

## Built-in operators

| Expression | Operator |
|---|---|
| `Id(i)` | Identity |
| `c(i, Up)`, `c(i, Down)` | Electron annihilation |
| `cdag(i, Up)`, `cdag(i, Down)` | Electron creation |
| `n(i)`, `nup(i)`, `ndn(i)` | Total, up, and down occupations |
| `double_occ(i)` | Double occupation |
| `Sz(i)`, `Sp(i)`, `Sm(i)` | Spin projection, raising, and lowering |
| `local_matrix(i, A, odd, name)` | Registered local matrix |

Use `H.add(coefficient, op1, op2, ...)` for an ordered product and `H.add_product(coefficient, ops)` for a dynamically assembled vector of operators. The compiler checks the complete Hamiltonian for Hermiticity and compatibility with the chosen global symmetry. The geometry is determined by the site indices in these products.

The [custom model example](https://github.com/liuzhaochen/AIforDMRG/blob/main/example/custom_example.cpp) demonstrates both electron and spin Hamiltonians. The [Hubbard helpers](https://github.com/liuzhaochen/AIforDMRG/blob/main/src/examples.hpp) define `cylinder_bonds(length, width, periodic)` and `hubbard(L, bonds, U, mu)` with onsite arrays for every site. The latter uses $+\mu_i n_i$ as its density term.
