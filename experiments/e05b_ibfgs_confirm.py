"""E05b - confirms the E05 choice for IBFGS at M = 64 (zeta_safety = 0.05, H0 = I), sweeping the
two axes on which E05 was least decisive: c1' and the curvature policy."""
from common import calibrated, base, executable, out_dir, report, sweep

AXES = {"direction.h8.c1p": [0.2, 0.4, 0.8],
        "direction.curvature": ["skip_if_not_positive", "powell_damping"]}

if __name__ == "__main__":
    exe = executable()
    for prob, M in (("ode", 64), ("laplace", 64)):
        d = out_dir(f"e05b_ibfgs_confirm/{prob}_M{M}")
        report(sweep.grid(exe, calibrated(base(prob, "ibfgs", M, max_time=300)), AXES, d), AXES)
