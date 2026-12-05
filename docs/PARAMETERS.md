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
  Hessian of `F` (Prop. 2.2 / H.6), estimated at `z0` and re-estimated at `k = 100, 400, …`.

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
| GMRES restart (Laplace adjoint) | legacy adaptive | _pending_ | E03 |
| block-SOR preconditioner ω | legacy fit `2.08188 − 2.52909/M^0.59664` | legacy fit | E03 |
| tolerance controller | fixed γ | calibrated γ with error feedback | H.12 checks below |
| ζ (IGD) | — (γ = 60, 3) | ζ = 0.03, first probe at k = 1 | E04 |
| c1', ζ, curvature, H₀ (IBFGS) | 10⁻³, — (γ = 10⁻³, 10⁻¹), skip, I | c1' = 0.4, ζ = 0.05 c1' = 0.02, skip, I | E05, E05b |
| step | `c/n_s` | `θ · 2 c1/(c2² L)` | Thm. 6.4, H.13; θ from E06 |
| tolerance ceiling | τ₀ | _pending_ | E07 |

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
