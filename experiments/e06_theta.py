"""E06 - fraction theta of the admissible step (H.13 needs theta < 1) and the scheduled
re-estimation of L. Run after E04/E05 have fixed zeta, c1' and the BFGS policy in the preset."""
from common import base, executable, out_dir, report, sweep

AXES = {"step.theta": [0.5, 0.7, 0.8, 0.9, 0.95, 0.99], "step.adapt": [True, False]}

if __name__ == "__main__":
    exe = executable()
    for prob, M in (("ode", 32), ("laplace", 32), ("ode", 64), ("laplace", 64)):
        for meth in ("gd", "igd", "ibfgs"):
            d = out_dir(f"e06_theta/{prob}_{meth}_M{M}")
            report(sweep.grid(exe, base(prob, meth, M, max_time=300), AXES, d), AXES)
