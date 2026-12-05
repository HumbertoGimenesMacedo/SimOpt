# Parameters of the `recommended` preset

Every free constant of SimOpt is set by a measurement, never by habit. The methods themselves
(SOR with eq. 2.48; AF1/ADI with periodic α and Thomas; preconditioned restarted GMRES; ARTEA;
IGDM-D with IGD and IBFGS) are those of the thesis and are not tuned here. What is tuned are
the constants the theory leaves free, under one rule: **H.8, H.12 and H.13 must hold together**,
so that Theorem 6.9 applies to every run made with the defaults.

Each decision below names the study in `experiments/` that produced it. Studies run the
`simopt` executable sequentially on one machine (timings comparable within a study), and every
run records the exact gradient norm at its final point, so a configuration that stops early
because of gradient error is visible, not rewarded.

The `thesis` preset is kept to reproduce Sec. 7.1 exactly; it is not a recommendation.

## How the theory couples the constants

* H.8 (5.10a)–(5.10b): `c1' ‖g̃‖² ≤ −g̃ᵀs` and `‖s‖ ≤ c2' ‖g̃‖`. The direction is normalized,
  so `c2' = 1`; steepest descent satisfies H.8 with `c1' = 1`.
* H.12: `‖g̃ − ∇F‖ ≤ ζ ‖∇F‖` with `ζ < c1'/c2'`. ARTEA guarantees it when
  `γ1 ≤ ζ/(2 D_R)` and `γ2 ≤ ζ/(2 D_ψ)` (Sec. 4.1); the calibrated controller sets
  `ζ = safety · c1'/c2'` and measures `D_R`, `D_ψ`.
* Thm. 6.4 turns H.8 + H.12 into `c1 = (c1' − ζ c2')/(1 + ζ)²` and `c2 = c2'/(1 − ζ)` for the
  exact gradient, and H.13 / Lemma 6.5 require `t_k ≤ (2 c1 − γ)/(c2² L)`.
* The step is therefore `t = θ · 2 c1/(c2² L)` with `θ < 1`. `L` is the spectral radius of the
  Hessian of `F` (Prop. 2.2 / H.6), estimated at `z0` by central differences of tight gradients;
  for a non-quadratic `F` it is re-estimated at `k = 100, 400, 1600, …` and never decreased.

A small `ζ` costs solver work at every iteration but allows a long step; a large `ζ` makes
solves cheap but shrinks the step (for IGD the factor `2(1 − ζ)³/(1 + ζ)²` is 1.2 at ζ = 0.1
and 0.11 at ζ = 0.5). That trade-off, not the convergence proof, decides the defaults.

Two findings about the settings of Sec. 7.1 follow from these relations:

* IGD with `γ = (60, 3)` and `t = 1.15/12` (ODE) ends with `‖∇F‖ = 1.5–2.1·10⁻⁶` when
  `‖g̃‖ < 10⁻⁶`, i.e. an effective `ζ ≥ 0.43`; with that `ζ`, H.13 admits `t ≤ 0.18/L`, while
  `t = 1.15/12 ≈ 1.9/L` (L = 19.7 at z0, M = 32).
* IBFGS with `c1' = 10⁻³` admits `t ≤ 2·10⁻³/L`; Sec. 7.1 uses a step of order `1/L`.

## Decisions

| Parameter | `thesis` | `recommended` | Evidence |
|---|---|---|---|
| state initial guess | boundary (ODE), previous (Laplace) | previous | E02 |
| adjoint initial guess | previous (ODE), zero (Laplace) | previous | E02 |
| GMRES restart (Laplace adjoint) | legacy adaptive | m = 6 | E03, E03b |
| block-SOR preconditioner ω | legacy fit `2.08188 − 2.52909/M^0.59664` | optimal line-SOR weight (closed form) | E03, `simopt_omega_check` |
| SOR ω (ODE) | eq. (2.48) | eq. (2.48) | `simopt_omega_check` |
| tolerance controller | fixed γ | calibrated γ with error feedback | H.12 checks below |
| ζ (IGD) | — (γ = 60, 3) | ζ = 0.03, first probe at k = 1 | E04 |
| c1', ζ, curvature, H₀ (IBFGS) | 10⁻³, — (γ = 10⁻³, 10⁻¹), skip, I | c1' = 0.4, ζ = 0.05 c1' = 0.02, skip, I | E05, E05b |
| step | `c/n_s` | `θ · 2 c1/(c2² L)`; θ = 0.99 if F is quadratic (L exact), else θ = 0.9 with L re-estimated at k = 100, 400, … | Thm. 6.4, H.13, E06 |
| tolerance ceiling | τ₀ | τ₀ (Alg. 7) | E07 |

### E02 — initial guesses

Previous solution for both equations is fastest in every case, by 1.4× to 12×
(ODE IGD M = 32: 10.7 s vs 67–120 s; Laplace IGD M = 32: 3.4 s vs 21–41 s; GD: 3.4–3.6 s vs
4.6–13.7 s). Warm starts do not change the method: the solvers are still run to the tolerance
ARTEA prescribes.

### E03 — GMRES restart and preconditioner

The adjoint is a small share of the Laplace cost and the restart length barely matters: at
M = 32 (GD) m = 2–4 are within 4 % (best m = 3), at M = 64 (IBFGS) m = 2–6 are within 8 % of the
adjoint time. The legacy fit of the preconditioner's relaxation factor (≈ 1.76 at M = 32) is the
best or within a few percent of the best in both cases; fixed ω ≤ 1.6 is 15–40 % slower.

### The calibrated γ must be corrected with the run's own error

Probes from cold starts underestimate `D_R`, `D_ψ` for the warm-started solves of the run (the
error a warm start leaves is smooth, where `‖A⁻¹‖` is largest). With probes only, the measured
ratio `‖g̃ − ∇F‖/‖∇F‖` (`output.check_h12_every`) exceeded ζ in 36 % (Laplace IBFGS, ζ = 0.25)
and 70 % (Laplace IGD, ζ = 0.5) of the iterations, while the ODE was over-solved by 15×. With
the error feedback (the probe's tight gradient is compared with the run's gradient at the same
point and the scale of D corrected), violations fall to a few percent, concentrated in the first
iterations, and the ODE no longer over-solves.

### E04 — ζ for IGD

ζ is the only free constant of IGD (c1' = c2' = 1). Small ζ means tighter solves but a longer
step (factor `2(1 − ζ)³/(1 + ζ)²`: 1.82 at ζ = 0.03, 0.11 at ζ = 0.5); the step wins down to
ζ ≈ 0.03, below which the extra solver work stops paying. Seconds to `‖g̃‖ ≤ 10⁻⁶`
(K = first probe iteration):

| ζ | ODE M=32 | Laplace M=32 | Laplace M=48 |
|---|---|---|---|
| 0.01 | 0.89–0.91 | 0.92–1.11 | 3.40–3.60 |
| **0.03** | **0.85** | **0.88**–0.95 | **2.84**–2.91 |
| 0.10 | 1.07–1.10 | 0.95–1.06 | 2.81–3.01 |
| 0.20 | 1.79–1.86 | 1.24–1.40 | 3.35–4.09 |
| 0.50 | 11.7 | 3.4 | 11.2–12.3 |

(For reference, the thesis settings take 4.8 s on ODE M = 32.) K = 1 and K = 10 are within
noise; K = 1 is kept because it starts the error feedback earliest. Every run ends with an exact
gradient norm of 1.00·10⁻⁶ ± 0.3 %: with H.12 enforced, the stopping test on `g̃` is a test on
`∇F`.

### E05 — IBFGS: c1', ζ, curvature policy, H₀

All 144 combinations (c1' ∈ {0.05, …, 0.8}, ζ_safety ∈ {0.05, 0.2, 0.5}, skip / Powell,
H₀ = I / Shanno–Phua) on ODE and Laplace, M = 32. Individual timings are noisy (with a constant
step the path, and the number of rejected BFGS pairs, changes discretely with the constants), so
the choice is by the geometric mean over both problems and by medians per axis:

* ζ_safety: median 2.6 s (0.05), 3.9 s (0.2), 11.1 s (0.5) on the ODE; 0.86 / 1.06 / 1.50 s on
  Laplace. Small ζ wins, as for IGD.
* c1': 0.05 is far too small (median 37 s on the ODE: the step factor scales with c1'); 0.4–0.8
  are equivalent.
* H₀: identity is better on Laplace (median 0.77 vs 1.63 s), Shanno–Phua slightly better on the
  ODE (4.6 vs 5.8 s); identity wins overall.
* Curvature: skip and Powell damping are within noise.

Best geometric mean: c1' = 0.4, ζ_safety = 0.05, skip, H₀ = I (0.40 s ODE, 0.28 s Laplace).

Under H.8 + H.13 the BFGS direction is normalized to `‖s‖ = c2'‖g̃‖` and the step is constant,
so IBFGS gains from the direction's angle only, not from its quasi-Newton length; with the
admissible step IBFGS is therefore not systematically faster than IGD on these problems. That is
a property of the theory's constant-step regime, not of the implementation.

### E03 (M = 64, GD) and solver kernels

For GD at M = 64 the adjoint is three quarters of the time (tight fixed tolerance): m = 3, 4, 6
give 41.3, 42.7, 46.4 s. The GMRES kernel was then rewritten (four-way reductions, CGS2 with one
fused sweep per pass), which lowers the cost per iteration from 14.5–16 to 10–12 ns per unknown
and makes longer restarts cheaper; E03b re-measures m with the new kernel.

E03b, same GD run with the new kernel (identical iterates for every m, so only the solver cost
differs): m = 3, 4, 6 give 31.7, 29.6, 28.9 s (adjoint 25.8, 24.2, 23.7 s), against 41–46 s with
the previous kernel. m = 6 is the default. (In the IBFGS run the iterates differ with m, so total
adjoint work there reflects the path, not the restart length.)

### E05b — IBFGS confirmation at M = 64

Seconds to `‖g̃‖ ≤ 10⁻⁶` (ζ = 0.05 c1', H₀ = I):

| c1' | curvature | ODE M=64 | Laplace M=64 |
|---|---|---|---|
| 0.2 | skip | 5.69 | 3.57 |
| **0.4** | **skip** | **3.47** | **4.88** |
| 0.8 | skip | 2.51 | 5.20 |
| 0.2 | Powell | 9.17 | 2.92 |
| 0.4 | Powell | 7.19 | 4.39 |
| 0.8 | Powell | 4.72 | 4.79 |

Skip beats Powell damping on the ODE at every c1' and is within noise on Laplace. Over the four
cases of E05 and E05b (ODE and Laplace, M = 32 and 64) the geometric mean is 1.17 s for c1' = 0.4
and 1.56 s for c1' = 0.8, so c1' = 0.4 with skip stays the default. For comparison, the thesis
settings take 116 s (ODE M = 64) with this code and 47.5 s with the pre-2.0 code.

### E06 — fraction θ of the admissible step

`θ < 1` must cover two things: the slack `γ > 0` of H.13, and the error of the estimated `L`.
Estimated at one point, `L` is a lower bound of the Lipschitz constant on the level set unless the
Hessian is constant. Seconds (re-estimation on; "div." = diverged):

| case | θ = 0.5 | 0.8 | 0.9 | 0.95 | 0.99 |
|---|---|---|---|---|---|
| ODE GD 32 | 6.65 | 4.45 | 4.08 | 3.91 | div. |
| ODE IGD 32 | 1.73 | 1.16 | 0.92 | 0.85 | 0.81 |
| ODE IBFGS 32 | 3.68 | 1.16 | 0.38 | 0.53 | 0.29 |
| Laplace GD 32 | 3.55 | 2.35 | 2.41 | 2.25 | 2.21 |
| Laplace IGD 32 | 0.77 | 0.62 | 0.52 | 0.48 | 0.48 |
| Laplace IBFGS 32 | 0.84 | 0.54 | 0.17 | 0.20 | 0.15 |
| ODE GD 64 | | | 20.9 | | div. |
| ODE IGD 64 | | | 6.11 | | 5.50 |
| ODE IBFGS 64 | | | 4.14 | | 1.79 |
| Laplace GD 64 | | | 29.4 | | 29.1 |
| Laplace IGD 64 | | | 6.49 | | 4.24 |
| Laplace IBFGS 64 | | | 5.15 | | 4.19 |

On the ODE, `L` grows from 19.68 at `z0` to 20.24 along the path; GD, whose admissible step is
exactly `2/L`, diverges at θ = 0.99 (with or without re-estimation, before the first re-estimate
at k = 100). The Laplace objective is quadratic (the state is linear in z), its `L` is exact
(53.75 at M = 32), and θ = 0.99 is safe and fastest for every method. Hence `theta = "auto"`:
0.99 when the problem declares a constant Hessian (`Problem::constantHessian()`, then nothing is
re-estimated), 0.9 with scheduled re-estimation otherwise, a 10 % margin for the growth of `L`.

### E07 — tolerance ceiling

Removing the ceiling `τ ≤ τ₀` of Alg. 7 changes nothing measurable: IGD produces the same
iterates (ODE 0.83–0.92 s, Laplace 0.49–0.55 s, noise), IBFGS within its path noise. The ceiling
of Alg. 7 is kept.

## Validation: `thesis` vs `recommended`

`experiments/validate.py` runs both presets for every method, problem and M ∈ {32, 64} with
`ε = 10⁻⁶` (same code, same machine; figures in `docs/figures/`). `‖∇F‖` is the exact gradient
norm at the final point.

![speedup](figures/speedup.png)

| problem | M | method | thesis s | recommended s | speed-up | thesis ‖∇F‖ | recommended ‖∇F‖ |
|---|---|---|---|---|---|---|---|
| ODE | 32 | GD | 9.87 | 3.60 | 2.7× | 1.00e-6 | 1.00e-6 |
| ODE | 32 | IGD | 4.64 | 0.85 | 5.5× | **1.77e-6** | 1.00e-6 |
| ODE | 32 | IBFGS | 2.56 | 0.43 | 5.9× | 1.00e-6 | 1.00e-6 |
| ODE | 64 | GD | 93.0 | 23.6 | 3.9× | 1.00e-6 | 1.00e-6 |
| ODE | 64 | IGD | 51.2 | 5.54 | 9.2× | **2.12e-6** | 1.00e-6 |
| ODE | 64 | IBFGS | 119 | 4.42 | 27× | 1.00e-6 | 1.00e-6 |
| Laplace | 32 | GD | 4.01 | 2.40 | 1.7× | 9.99e-7 | 1.00e-6 |
| Laplace | 32 | IGD | 0.60 | 0.46 | 1.3× | **1.48e-6** | 9.99e-7 |
| Laplace | 32 | IBFGS | 0.20 | 0.50 | 0.4× | 9.86e-7 | 1.00e-6 |
| Laplace | 64 | GD | 57.8 | 28.4 | 2.0× | 9.99e-7 | 9.99e-7 |
| Laplace | 64 | IGD | 6.18 | 4.87 | 1.3× | **1.34e-6** | 9.97e-7 |
| Laplace | 64 | IBFGS | 1.34 | 4.20 | 0.3× | 9.92e-7 | 9.99e-7 |

* Every `recommended` run ends at `‖∇F‖ = 10⁻⁶` to within 0.3 % (H.12 holds, so the test on `g̃`
  is a test on `∇F`); the thesis IGD runs stop at `‖∇F‖` = 1.3–2.1·10⁻⁶.
* The one case the `recommended` preset loses is IBFGS on Laplace (2.5–3× slower). The thesis
  run uses `t = 0.0267 ≈ 1.44/L` with `c1' = 10⁻³`, about 700 times the step H.13 admits for that
  `c1'` (≈ `2·10⁻³/L`), and lets BFGS take directions almost orthogonal to `−g̃`, which on this
  quadratic problem are close to Newton directions. Under H.8 + H.13 the step is at most
  `2 c1'/L`, so wide-angle directions (small `c1'`) come with proportionally small steps; the
  `recommended` preset stays inside the theory and pays for it here. Running outside the
  hypotheses remains possible with explicit settings (or `preset = thesis`), but then Theorem 6.9
  does not cover the run.

### Relaxation factors (`simopt_omega_check`)

**ODE, eq. (2.48).** For the tridiagonal Toeplitz matrix of `z0 y'' + z1 y' + z2 y` (sub-, main and
super-diagonal `a, b, c`) the Jacobi spectral radius is `ρ_J = 2√(ac) cos(π/(M+1))/|b|` and the
matrix is consistently ordered, so `ω = 2/(1 + √(1 − ρ_J²))` is Young's optimum (with `ac < 0`
the Jacobi eigenvalues are imaginary and the same expression gives `2/(1 + √(1 + |ρ_J|²)) < 1`,
again optimal). Brute force over ω (step 5·10⁻⁴, cold start to a 10⁻¹⁰ relative residual) puts
the minimum 0.0003–0.0018 above the formula for three z and M = 32–256; at the formula SOR needs
1–10 % more iterations, the transient of the 2×2 Jordan block that SOR has at exactly the optimal
ω (error ~ n ρⁿ). The effect is a finite-n one and depends on the tolerance; the warm-started
solves of the inexact methods take 1–14 SOR iterations, so (2.48) is kept as is.

**Laplace adjoint preconditioner.** One forward block-SOR sweep with column blocks
`T = tridiag(1, −4, 1)`. Block Jacobi has spectral radius `ρ = cos(πh)/(2 − cos(πh))`,
`h = 1/(M+1)`, the matrix is block consistently ordered, and Young's formula gives
`ω = 2/(1 + √(1 − ρ²))` (1.7637, 1.8722, 1.9334 at M = 32, 64, 128). The fit of the original code
approximates it (1.7620, 1.8704, 1.9420) and drifts with M. GMRES(6), cold, tol 10⁻⁸:

| M | closed form | legacy fit | fastest in the sweep (step 0.02) |
|---|---|---|---|
| 32 | 96 it, 1.01 ms | 96 it, 1.05 ms | the closed form |
| 64 | 180 it, 8.0 ms | 198 it, 9.0 ms | ω = 1.88: 186 it, 8.0 ms |
| 128 | 390 it, 70.8 ms | 432 it, 79.2 ms | the closed form |

In a full GD run (Laplace, M = 64) the adjoint takes 6 % fewer GMRES iterations than with the
fit. The closed form is the default; the thesis preset keeps the fit.

### E05c — curvature test with inexact gradients

`y = g̃_{k+1} − g̃_k` carries the gradient errors; under H.12 they can change `sᵀy` by at most
`‖s‖ ζ/(1 − ζ)(‖g̃_k‖ + ‖g̃_{k+1}‖)`. The noise-aware test (update only if `sᵀy` exceeds κ times
that bound) is never better than the plain one (`sᵀy > √ε_mach ‖s‖‖y‖`, which keeps H positive
definite), seconds:

| test | ODE 32 | Laplace 32 | ODE 64 | Laplace 64 |
|---|---|---|---|---|
| plain | **0.49** | **0.42** | **3.86** | **4.99** |
| noise-aware κ = 0.5 | 2.14 | 1.10 | 10.1 | 8.96 |
| noise-aware κ = 1 | 2.25 | 1.01 | 11.2 | 9.79 |
| noise-aware κ = 2 | 2.18 | 0.93 | 8.98 | 13.1 |

The worst-case bound rejects almost every pair (H stays ≈ I, no H.8 fallbacks left: the method
degenerates to IGD). The actual error in `y` is much smaller than the bound: consecutive gradients
come from warm-started solves at nearby points, so their errors are strongly correlated and mostly
cancel in the difference. Convergence does not depend on the quality of H (H.8 is enforced on
every direction), only speed does, and the plain test is kept.
