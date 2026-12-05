"""E09c - certified gamma on the ODE vs the calibrated controller. The ODE's constants depend on z:
they are computed at an anchor and bounded elsewhere by perturbation bounds until these inflate
them by max_inflation (then a new anchor). Timed runs without checks; separate runs with
output.check_h12_every = 1 count iterations with ||g~ - grad F|| > zeta ||grad F||."""
import json
from pathlib import Path

import pandas as pd

from common import base, executable, out_dir, sweep
from e08_remaining import h12_violations

CASES = [("ode", m, M) for M in (32, 64) for m in ("igd", "ibfgs")]
VARIANTS = {"calibrated": None}
for s in (0.1, 0.2, 0.3, 0.5, 0.8):
    VARIANTS[f"cert_s{s}"] = {"type": "certified", "zeta_safety": s, "max_inflation": 0.1}
for mi in (0.03, 0.3):
    VARIANTS[f"cert_s0.3_inf{mi}"] = {"type": "certified", "zeta_safety": 0.3, "max_inflation": mi}
CHECKED = {"calibrated", "cert_s0.3"}

if __name__ == "__main__":
    exe = executable()
    rows = []
    for prob, meth, M in CASES:
        d = out_dir(f"e09c_certified_ode/{prob}_{meth}_M{M}")
        for name, g in VARIANTS.items():
            cfg = base(prob, meth, M, max_time=300)
            if g is not None:
                cfg["oracle"] = {"gamma": g}
            row = sweep.run_one(exe, cfg, {}, d, tag=name)
            p = Path(row["path"]) / "run.json"
            rec = json.loads(p.read_text()) if p.exists() else {}
            c = rec.get("certification", {})
            row.update(recomp=c.get("recomputations"), const_s=c.get("constants_seconds"),
                       misses=c.get("gradient_bound_misses"))
            if name in CHECKED:  # certified variants with fresh constants hold H.12 by construction
                chk = dict(cfg)
                chk["output"] = {"fields": False, "every": "auto", "check_h12_every": 1}
                rc = sweep.run_one(exe, chk, {}, d / "h12", tag=name)
                row["h12_viol"], row["h12_max"] = h12_violations(rc["path"])
            row.update(case=f"{prob}_{meth}_M{M}", gamma=name)
            rows.append(row)
            print(name, row["case"], row["seconds"], row.get("h12_viol"), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir("e09c_certified_ode") / "results.csv", index=False)
    cols = ["case", "gamma", "converged", "iterations", "seconds", "state_s", "adjoint_s", "probe_s",
            "recomp", "const_s", "misses", "h12_viol", "h12_max", "ref_grad_norm"]
    with pd.option_context("display.width", 250, "display.float_format", "{:.3g}".format):
        print(df[cols].to_string(index=False))
