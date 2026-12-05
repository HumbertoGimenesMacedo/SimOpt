"""E04 - tolerance controller of ARTEA for IGD and IBFGS.

Fixed gamma (thesis), and the calibrated gamma that enforces H.12 (||e|| <= zeta ||grad F||) with
zeta = safety * c1'/c2' (IBFGS) or the IGD bound, over its options. Decision metric: wall time
subject to the exact final gradient norm being <= 1.05 eps (no false convergence)."""
import pandas as pd

from common import base, executable, out_dir, sweep

GAMMAS = [
    {"type": "fixed"},  # thesis values from the preset
    {"type": "calibrated", "zeta_safety": 0.5, "cost_split": "measured"},
    {"type": "calibrated", "zeta_safety": 0.9, "cost_split": "measured"},
    {"type": "calibrated", "zeta_safety": 0.5, "cost_split": "equal"},
    {"type": "calibrated", "zeta_safety": 0.9, "cost_split": "equal"},
    {"type": "calibrated", "zeta_safety": 0.9, "cost_split": "measured", "d_margin": 1.0},
    {"type": "calibrated", "zeta_safety": 0.9, "cost_split": "measured", "first_probe_gap": 100},
]

if __name__ == "__main__":
    exe = executable()
    for prob, meth, M in (("ode", "igd", 32), ("ode", "ibfgs", 32), ("laplace", "igd", 32),
                          ("laplace", "ibfgs", 32), ("laplace", "igd", 48), ("ode", "igd", 64)):
        d = out_dir(f"e04_tolerance_controller/{prob}_{meth}_M{M}")
        rows = []
        for i, g in enumerate(GAMMAS):
            params = {} if g["type"] == "fixed" else {"oracle.gamma": g}
            rows.append(sweep.run_one(exe, base(prob, meth, M), params, d, tag=f"v{i}"))
            rows[-1]["gamma"] = str(g)
            print(rows[-1]["gamma"], rows[-1]["stop"], f"{rows[-1]['seconds']:.3g}s", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(d / "results.csv", index=False)
        print(df[["gamma", "stop", "iterations", "seconds", "ref_grad_norm"]].to_string(index=False))
