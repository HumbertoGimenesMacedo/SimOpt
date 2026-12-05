"""E05c - BFGS curvature test with inexact gradients: y = g~_{k+1} - g~_k carries the gradient
errors, |s'(e_{k+1} - e_k)| <= ||s|| zeta/(1-zeta) (||g~_k|| + ||g~_{k+1}||) under H.12. Compares
the plain test s'y > eps ||s|| ||y|| with the noise-aware one (margin kappa times that bound)."""
from common import calibrated, base, executable, out_dir, report, sweep

CASES = [("skip_if_not_positive", None), ("noise_aware_skip", 0.5), ("noise_aware_skip", 1.0),
         ("noise_aware_skip", 2.0)]

if __name__ == "__main__":
    exe = executable()
    for prob, M in (("ode", 32), ("laplace", 32), ("ode", 64), ("laplace", 64)):
        d = out_dir(f"e05c_noise_aware/{prob}_M{M}")
        rows = []
        for cur, kappa in CASES:
            params = {"direction.curvature": cur}
            if kappa is not None:
                params["direction.kappa"] = kappa
            rows.append(sweep.run_one(exe, calibrated(base(prob, "ibfgs", M, max_time=300)), params, d))
        import pandas as pd
        df = pd.DataFrame(rows)
        if "direction.kappa" not in df:
            df["direction.kappa"] = None
        report(df, ["direction.curvature", "direction.kappa"])
