# Examples

Build the library as described in [Installation](installation.md), then run these examples from the repository root. Each linked file contains a complete C++ program.

```bash
mkdir -p runs/examples
build/native/custom_example
build/native/initial_state_example runs/examples/initial.mps
build/native/complex_example runs/examples/complex.mps
build/native/research_example runs/examples/research.mps 64 4
build/native/spin_cylinder auto 256 6 8 0
```

Pass an optional scratch directory to either research example to enable disk-backed environments.

```bash
build/native/research_example runs/examples/research-disk.mps 64 4 /tmp
build/native/complex_example runs/examples/complex-disk.mps /tmp
```

| Example | What it demonstrates |
|---|---|
| [custom_example.cpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/example/custom_example.cpp) | Custom electron and spin Hamiltonians, five symmetry modes, local operators |
| [initial_state_example.cpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/example/initial_state_example.cpp) | Random, Abelian product and SU(2) coupled states, saving and warm starts |
| [complex_example.cpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/example/complex_example.cpp) | Complex128 Hubbard ring with flux, complex correlations and optional disk environments |
| [research_example.cpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/example/research_example.cpp) | Hubbard cylinder, sweep schedules, post-expansion, checkpoints, measurements and optional disk environments |
| [spin_cylinder_example.cpp](https://github.com/liuzhaochen/AIforDMRG/blob/main/example/spin_cylinder_example.cpp) | J₁–J₂ cylinder and sweep performance measurements |

`src/aifordmrg.hpp` is the public umbrella header. It includes `solver.hpp` (real MPS, DMRG, measurements), `complex.hpp` (complex MPS and DMRG), `model.hpp` (sites and operators) and `examples.hpp` (Hubbard and geometry helpers). `src/main.cpp` implements the standalone Hubbard command-line executable.

The [custom C++ checkpoint tutorial](checkpoints.md#custom-c-program) includes a complete resumable model program. The [batch measurement tutorial](observables.md#batch-measurements-and-shared-contractions) includes a standalone C++ analysis program, and the [Observers](observers.md) page shows callback examples for measurements and stopping.
