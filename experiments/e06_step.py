"""E06 - constant step t = c / (number of measurements). The thesis fixes the form (Prop. 2.2,
Thm. 6.9) and c = 1.15 (ODE) / 3.5 (Laplace); this study measures time and robustness around c."""
from common import base, executable, out_dir, sweep

C = {"ode": (1.15, 12), "laplace": (3.5, None)}

if __name__ == "__main__":
    exe = executable()
    for prob, M in (("ode", 32), ("laplace", 32)):
        for meth in ("gd", "igd", "ibfgs"):
            d = out_dir(f"e06_step/{prob}_{meth}_M{M}")
            c0, n = C[prob]
            n = n or 4 * (M + 1)
            ts = [f * c0 / n for f in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)]
            df = sweep.grid(exe, base(prob, meth, M, stop={"max_time": 600}), {"step.t": ts}, d)
            print(df[["step.t", "stop", "iterations", "seconds", "ref_grad_norm"]].to_string(index=False))
