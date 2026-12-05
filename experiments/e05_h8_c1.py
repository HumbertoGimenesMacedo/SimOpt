"""E05 - H.8 constants for IBFGS: c1' (acceptance of the quasi-Newton direction). c2' = 1 is
fixed by the normalization of Sec. 7.1. Metric: wall time; fallbacks reported."""
from common import base, executable, out_dir, sweep

if __name__ == "__main__":
    exe = executable()
    for prob, M in (("ode", 32), ("laplace", 32), ("ode", 64), ("laplace", 48)):
        d = out_dir(f"e05_h8_c1/{prob}_M{M}")
        df = sweep.grid(exe, base(prob, "ibfgs", M), {"direction.h8.c1p": [1e-4, 1e-3, 1e-2, 0.1, 0.3]}, d)
        print(df[["direction.h8.c1p", "stop", "iterations", "seconds", "fallbacks", "ref_grad_norm"]].to_string(index=False))
