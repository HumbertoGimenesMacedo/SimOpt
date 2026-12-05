# SimOpt

**Inexact first-order methods with general directions for PDE/ODE-constrained optimization.**

SimOpt is the reference implementation of the methods defined in the doctoral thesis
*Métodos inexatos de primeira ordem com direções gerais em otimização restrita por equações
diferenciais* (TD008/2026, ITA/UNIFESP): the adaptive-tolerance gradient oracle **ARTEA**
(Ch. 4, Alg. 7) and the inexact descent framework **IGDM-D** (Ch. 6), instantiated as the inexact
gradient method (IGD) and the inexact BFGS method (IBFGS) of Sec. 7.1, applied to the two
parameter-estimation problems of Ch. 2.

| Layer | What it contains |
|---|---|
| `linalg` | Prefactored Toeplitz Thomas (single, batched, accumulate), SOR in correction form, matrix-free restarted GMRES |
| `problems` | `SecondOrderOde` (SOR with the relaxation factor of eq. 2.48, state and adjoint) and `Laplace2D` (AF1/ADI with periodic α, nα = 5, for the state; preconditioned restarted GMRES for the adjoint) |
| `oracle` | `ArteaOracle` (Alg. 7) with pluggable tolerance controllers: fixed γ, scheduled γ, a calibrated γ (probes plus error feedback) and the default certified γ, computed from the exact constants of the gradient-error bound so that H.12 holds at every iteration; Hessian-based curvature estimate; `FixedToleranceOracle` for the exact-gradient reference method (GD) |
| `optim` | `Igdmd` (constant, diminishing, or the admissible step of H.13 `θ·2c1/(c2²L)` with L from the Hessian of F), direction rules (steepest descent, BFGS with selectable curvature policy and H₀ scaling), and the `H8Safeguard` decorator that enforces (5.10a)–(5.10b) for any inner rule |
| `app` | JSON configuration with presets, the `simopt` command line, and versioned run directories |
| `python/simopt_analysis` | Readers, publication figures (vector PDF, colour-blind-safe), parameter sweeps |

The kernels allocate nothing inside the iteration loops, assemble the reduced gradient in O(M)
without Jacobians, and are tested against finite differences, analytical solutions and the
theoretical invariants (secant equation, positive definiteness, H.8, H.12).

## Build

Requirements: a C++20 compiler (GCC ≥ 11, Clang ≥ 14, MSVC 19.30), CMake ≥ 3.21, Ninja.
nlohmann_json and Catch2 v3 are used if installed and fetched otherwise.

```bash
cmake --preset release            # -O3, LTO; "native" adds -march=native
cmake --build --preset release
ctest --preset release            # unit, contract and theory tests
```

Presets: `release`, `native`, `debug` (AddressSanitizer + UBSan), `debug-nosan`.

`simopt_bench` (option `SIMOPT_BUILD_BENCH`, on by default) times cold solves of every solver and
reports the cost per iteration and unknown. On an i5-11400H (release, GCC 16): SOR ≈ 3 ns, AF1 ≈
3–3.7 ns and preconditioned GMRES ≈ 10–12 ns per iteration per unknown (GMRES does one stencil
product, one block-SOR sweep and CGS2 per iteration).

## Run

```bash
# thesis settings (Sec. 7.1), ODE problem, IBFGS, M = 64
build/release/simopt run configs/thesis/ode_ibfgs.json

# any value can be overridden from the command line
build/release/simopt run configs/recommended/laplace_igd.json --set problem.M=48 --out runs/lap48

simopt resolve configs/thesis/ode_igd.json     # print the fully resolved configuration
simopt check-gradient configs/thesis/ode_gd.json  # adjoint vs finite differences
simopt defaults thesis ode ibfgs                # preset defaults
```

A configuration names a `preset` and overrides what it needs:

```json
{
  "preset": "recommended",
  "method": "ibfgs",
  "problem": { "type": "laplace", "M": 64 },
  "output":  { "dir": "runs/laplace_ibfgs_M64" }
}
```

* `thesis` reproduces the settings of Sec. 7.1 (γ₁ = 60, γ₂ = 3 for IGD; γ = 10⁻³ / 10⁻¹ for
  IBFGS; τ = 10⁻⁹ for GD; ε = 10⁻⁶; constant steps inversely proportional to the number of
  measurements).
* `recommended` keeps every method unchanged and sets the free parameters (tolerance controller,
  curvature policy, H₀ scaling, initial guesses, GMRES restart, ...) to the values chosen by the
  studies in `experiments/` (see `docs/PARAMETERS.md`).

Each run writes a directory with `run.json` (resolved configuration, problem description,
summary, exact gradient norm at the final point, build information), `iterations.csv`,
`measurements.csv` and `field_u.csv`.

## Figures

```bash
pip install -e python
simopt-analysis summary runs/thesis/*
simopt-analysis plot runs/thesis/ode_* --out figures/
```

Figures are vector PDF with embedded TrueType fonts (plus 600 dpi PNG), in a fixed
colour-blind-safe palette with a redundant marker and line style per series.

## Repository layout

```
include/simopt/   public headers (core, linalg, problems, oracle, optim, instrument, app)
src/              implementation
apps/simopt/      command-line program
tests/            Catch2 tests
configs/          thesis and recommended configurations
experiments/      parameter studies that justify the recommended preset
python/           simopt_analysis package
docs/             architecture and parameter notes
legacy/           pre-2.0 code, kept for the back-to-back validation
```

## Citation

If you use SimOpt, please cite the thesis that defines the methods it implements
(see `CITATION.cff`; GitHub shows a "Cite this repository" button):

> MACEDO, H. G. *Métodos inexatos de primeira ordem com direções gerais em otimização
> restrita por equações diferenciais: análise de convergência e de propagação de erro.*
> Tese (Doutorado em Pesquisa Operacional), ITA/UNIFESP, São José dos Campos, 2026.

## License

MIT, see `LICENSE`. © 2025–2026 Humberto Gimenes Macedo.
