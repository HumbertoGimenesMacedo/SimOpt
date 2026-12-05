"""E01 - IBFGS update policy (curvature rule x H0 scaling x H.8 test point).

The method of Sec. 7.1 is fixed (BFGS inverse update, normalized direction ||s|| = ||g~||, H.8
safeguard with c1' = 1e-3, constant step). What is free is how a pair (s, y) is admitted when
s'y is not reliably positive, how H0 is scaled, and whether (5.10a) is tested before or after
normalization. Decision metric: wall time to ||g~|| <= 1e-6, with iterations and the exact final
gradient norm reported (H.12 sanity)."""
from common import base, executable, out_dir, sweep

AXES = {
    "direction.curvature": ["skip_if_not_positive", "noise_aware_skip", "powell_damping", "legacy_heuristic"],
    "direction.h0": ["identity", "shanno_phua"],
    "direction.h8.test": ["after", "before"],
}

if __name__ == "__main__":
    exe = executable()
    for prob, M in (("ode", 32), ("laplace", 32), ("ode", 64), ("laplace", 48)):
        d = out_dir(f"e01_ibfgs_update/{prob}_M{M}")
        df = sweep.grid(exe, base(prob, "ibfgs", M, preset="thesis"), AXES, d)
        cols = list(AXES) + ["stop", "iterations", "seconds", "fallbacks", "ref_grad_norm"]
        print(df[cols].sort_values("seconds").to_string(index=False))
