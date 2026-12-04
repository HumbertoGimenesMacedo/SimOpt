# SimOpt - Simulation-Based Optimization Framework

Welcome to **SimOpt**, a modular C++ framework for simulation-based optimization of engineering problems modeled by differential equations.

---

## 📦 Features

- Gradient-based optimization with exact and inexact schemes
- Modular solver infrastructure for:
  - 2D Laplace PDEs (via ADI + block Thomas)
  - 1D second-order ODEs (time marching)
- Separation of simulation logic (`Simulator`) and optimization logic
- Inexact primal/adjoint solvers with adaptive tolerances
- Extensive diagnostic and benchmarking support
- Python-friendly CSV and JSON outputs for post-analysis

---

## 🧩 Project Structure

```
include/         # Header files (interfaces, utilities, status/configuration)
src/             # Core C++ source files
test/            # Catch2-based unit tests
experiments/     # Self-contained numerical experiments
outputs/         # Results and diagnostics (CSV/JSON/logs)
docs/            # Design notes (Doxygen HTML is generated, not committed)
```

---

## 🔨 Build System

Uses `make` with intelligent modes:

```bash
make                  # Builds main executable (release/debug based on BUILD_MODE)
make tests            # Builds and runs all unit tests
make experiments      # Builds all experiment binaries (from experiments/)
make run_exp NAME=xyz # Builds and runs experiment_$(NAME)
make clean            # Removes build/ and bin/ folders
```

You can switch between build modes using:

```bash
make BUILD_MODE=release   # Enables optimizations, disables asserts
make BUILD_MODE=debug     # Default; includes -g, no -DNDEBUG
```

You can also pass preprocessor flags like:

```bash
make HISTORY=1            # Enables history logging (adds -DHISTORY)
```

---

## 🧪 Unit Testing

- Tests are written with **Catch2**
- Organized per component: `test/test_*.cpp`
- Only one file contains `#define CATCH_CONFIG_MAIN`

To run tests:

```bash
make tests
```

You can filter tests using tags:

```bash
make tests TAG=linear     # Runs only tests with [linear] tag
```

---

## 🧠 Key Classes

| Class              | Responsibility                                   |
|-------------------|--------------------------------------------------|
| `Simulator`        | Abstract base for simulation models             |
| `LaplaceSimulator`| Solves 2D Laplace problems (ADI + Thomas)        |
| `LinearAlgebra`    | Static solvers like `thomas`, `blockThomas`     |
| `OptSettings`      | Optimization configuration and consistency checks|
| `SolverStatus`     | Tracks primal/adjoint solver performance        |
| `OptStatus`        | Tracks optimizer performance (convergence, time)|
| `OptimizerBenchmark` | Automates parameter sweeps and profiling     |

---

## 🗂️ Output & Logging

Simulation and optimization results are saved under `outputs/`, including:

- Residual histories (`.csv`)
- Status snapshots (`.json`)
- Plot metadata (`plot_info.txt`)

Example:

```
outputs/
├── experiment_energy/
│   ├── residuals.csv
│   ├── solver_status.json
│   ├── opt_status.json
│   └── plot_info.txt
```

---

## 📝 Documentation

To generate developer documentation:

```bash
doxygen Doxyfile
xdg-open docs/html/index.html
```

---

## Citation

If you use SimOpt, please cite the thesis that defines the methods it implements
(see `CITATION.cff`; GitHub shows a "Cite this repository" button):

> MACEDO, H. G. *Métodos inexatos de primeira ordem com direções gerais em otimização
> restrita por equações diferenciais: análise de convergência e de propagação de erro.*
> Tese (Doutorado em Pesquisa Operacional), ITA/UNIFESP, São José dos Campos, 2026.

## License

MIT, see `LICENSE`. © 2025–2026 Humberto Gimenes Macedo.
