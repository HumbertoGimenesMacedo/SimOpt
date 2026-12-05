"""E05 - IBFGS: c1' (H.8), zeta_safety (H.12: zeta = safety * c1'/c2'), curvature policy and H0
scaling, chosen jointly, because the admissible step of H.13 depends on c1' and zeta:
t = theta * 2 c1 / (c2^2 L), c1 = (c1' - zeta)/(1 + zeta)^2, c2 = 1/(1 - zeta)  (c2' = 1)."""
from common import calibrated, base, executable, out_dir, report, sweep

AXES = {"direction.h8.c1p": [0.05, 0.1, 0.2, 0.4, 0.6, 0.8],
        "oracle.gamma.zeta_safety": [0.05, 0.2, 0.5],
        "direction.curvature": ["skip_if_not_positive", "powell_damping"],
        "direction.h0": ["identity", "shanno_phua"]}

if __name__ == "__main__":
    exe = executable()
    for prob, M in (("ode", 32), ("laplace", 32)):
        d = out_dir(f"e05_ibfgs_joint/{prob}_M{M}")
        report(sweep.grid(exe, calibrated(base(prob, "ibfgs", M, max_time=60)), AXES, d), AXES)
