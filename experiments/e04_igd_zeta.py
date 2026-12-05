"""E04 - IGD: the H.12 constant zeta (zeta_safety, since c1' = c2' = 1) and the probe schedule.

zeta trades solver work against the admissible step: Thm. 6.4 and H.13 give
t = theta * 2 (1 - zeta)^3 / ((1 + zeta)^2 L). Small zeta: tight solves, long steps; large zeta:
cheap solves, short steps. Metric: wall time to ||g~|| <= 1e-6; the exact final gradient is reported."""
from common import calibrated, base, executable, out_dir, report, sweep

AXES = {"oracle.gamma.zeta_safety": [0.01, 0.03, 0.1, 0.2, 0.3, 0.5],
        "oracle.gamma.first_probe_gap": [1, 10]}

if __name__ == "__main__":
    exe = executable()
    for prob, M in (("ode", 32), ("laplace", 32), ("laplace", 48)):
        d = out_dir(f"e04_igd_zeta/{prob}_M{M}")
        report(sweep.grid(exe, calibrated(base(prob, "igd", M)), AXES, d), AXES)
