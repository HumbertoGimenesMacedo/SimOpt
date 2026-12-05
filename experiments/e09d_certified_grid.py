"""E09d - certified gamma: finer zeta_safety grid (and c1' for IBFGS, whose zeta = safety c1'/c2')
on M = 32, 48, 64. H.12 holds by construction, so no check runs; every run reports the exact final
gradient norm and, for the ODE, the misses of the a-priori gradient bound.
    python experiments/e09d_certified_grid.py [ode|laplace ...]"""
import json
import sys
from pathlib import Path

import pandas as pd

from common import base, executable, out_dir, sweep

GRID = {"igd": {"oracle.gamma.zeta_safety": [0.05, 0.1, 0.15, 0.2, 0.3]},
        "ibfgs": {"oracle.gamma.zeta_safety": [0.03, 0.1, 0.2, 0.3, 0.5, 0.7],
                  "direction.h8.c1p": [0.2, 0.4, 0.8]}}

if __name__ == "__main__":
    exe = executable()
    problems = sys.argv[1:] or ["laplace", "ode"]
    rows = []
    for prob in problems:
        for meth, axes in GRID.items():
            for M in (32, 48, 64):
                d = out_dir(f"e09d_certified_grid/{prob}_{meth}_M{M}")
                cfg = base(prob, meth, M, max_time=120)
                cfg["oracle"] = {"gamma": {"type": "certified", "cost_split": "measured", "max_inflation": 0.3}}
                for r in sweep.grid(exe, cfg, axes, d).to_dict("records"):
                    p = Path(r["path"]) / "run.json"
                    c = json.loads(p.read_text()).get("certification", {}) if p.exists() else {}
                    r.update(case=f"{prob}_{meth}_M{M}", misses=c.get("gradient_bound_misses"),
                             recomp=c.get("recomputations"), const_s=c.get("constants_seconds"))
                    rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir("e09d_certified_grid") / f"results_{'_'.join(problems)}.csv", index=False)
    keys = ["direction.h8.c1p", "oracle.gamma.zeta_safety"]
    df["direction.h8.c1p"] = df.get("direction.h8.c1p", pd.Series(dtype=float)).fillna("-")
    for meth in GRID:
        sub = df[df.case.str.contains(f"_{meth}_")]
        piv = sub.pivot_table(index=keys, columns="case", values="seconds", aggfunc="first")
        piv["geomean"] = piv.prod(axis=1) ** (1.0 / piv.shape[1])
        piv = piv.join(sub.groupby(keys)["converged"].all())
        with pd.option_context("display.width", 250, "display.float_format", "{:.3g}".format):
            print(piv.sort_values("geomean").to_string(), flush=True)
