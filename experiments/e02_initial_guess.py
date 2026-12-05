"""E02 - initial guesses of the state and adjoint solvers (zero | boundary | previous).

Solver-level choice; the method is unchanged. Metric: wall time of IGD (thesis gammas), the
method that solves the most systems, and GD (fixed tolerances)."""
import sys
from common import calibrated, base, executable, out_dir, sweep

CASES = {
    "ode": {"problem.state_guess": ["zero", "boundary", "previous"],
            "problem.adjoint_guess": ["zero", "previous"]},
    "laplace": {"problem.state_guess": ["zero", "previous"],
                "problem.adjoint_guess": ["zero", "previous"]},
}

if __name__ == "__main__":
    exe = executable()
    M = {"ode": 32, "laplace": 32}
    for prob, axes in CASES.items():
        for meth in ("igd", "gd"):
            d = out_dir(f"e02_initial_guess/{prob}_{meth}_M{M[prob]}")
            df = sweep.grid(exe, calibrated(base(prob, meth, M[prob])), axes, d)
            print(df[list(axes) + ["iterations", "seconds", "state_iters", "adjoint_iters"]]
                  .sort_values("seconds").to_string(index=False))
