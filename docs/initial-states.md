# Initial MPS

The MPS input and the optimization cap can be chosen independently. The following examples use a four-site, half-filled electron system. For the DMRG calls, define `H` on these four electron sites and choose `Options opts` as in the [custom model example](getting-started.md#define-your-own-hamiltonian).

## Random MPS

```cpp
auto sites = electron_sites(4);
auto psi0 = random_mps(sites, ChargeSpinSU2{4, 0}, 4, 123);
```

The last two arguments are the initial cap and random seed. Calling `dmrg(H, ChargeSpinSU2{4, 0}, opts)` also creates a random MPS automatically, using the first stage cap and `opts.seed`.

## Product MPS

For U(1)×U(1), choose the actual local occupations and spins. The vector below represents |↑↓↑↓⟩ in the N=4, Sz=0 sector.

```cpp
std::vector<int> config = {1, 2, 1, 2};
auto psi0 = product_mps(sites, ChargeSz{4, 0}, config);
```

For U(1)×SU(2), specify the local irreps and optionally the intermediate doubled spins. The following state has two spin singlet pairs, on sites (0,1) and (2,3).

```cpp
std::vector<int> occupations = {1, 1, 1, 1};
std::vector<int> bond_twoS = {0, 1, 0, 1, 0};
auto psi0 = product_mps(sites, ChargeSpinSU2{4, 0},
                        occupations, bond_twoS);
```

The SU(2) fusion path has L+1 entries, starts with spin zero, ends with the target doubled spin and specifies how the local multiplets are coupled. If omitted, the library selects an allowed path.

| Site type | Local state indices |
|---|---|
| Electron, Abelian | 0 = empty, 1 = up, 2 = down, 3 = double |
| Electron, SU(2) | 0 = empty, 1 = single (spin 1/2), 2 = double |
| Spin-1/2, Abelian | 0 = up, 1 = down |
| Spin-1/2, SU(2) | 0 = spin-1/2 multiplet |

## Warm start

```cpp
auto psi0 = load_state("state.mps");
auto result = dmrg(H, std::move(psi0), opts);
```

All three methods produce a normalized right-canonical MPS with orthogonality center zero. The initial state determines the solver's symmetry sector. A saved MPS may be reused with a different Hamiltonian on compatible sites. For continuation of an interrupted calculation from a `.restart` file, use `opts.resume` with the sector-based `dmrg` overload. See [Recover a warm-start MPS from a checkpoint](checkpoints.md#recover-a-warm-start-mps-from-a-checkpoint) if the restart file is your only saved output.

Run [initial_state_example.cpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/example/initial_state_example.cpp) to see all three initial states optimized and a wavefunction reloaded for continuation.
