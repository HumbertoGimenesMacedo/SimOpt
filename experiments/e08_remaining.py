"""E08 - the free constants not covered by E02-E07, all admissible for the theory:

  A. ARTEA reduction factors rho_R, rho_psi (Alg. 7; Sec. 7.1 uses 0.5 and 0.1);
  B. calibrated-gamma internals: feedback target, margin on D, cost split between the equations
     (these move the margin between the actual gradient error and the bound of H.12, so every
     configuration is also re-run with output.check_h12_every to measure the fraction of
     iterations with ||g~ - grad F|| > zeta ||grad F||; the check costs a reference gradient
     per recorded row, so timings come from a separate run without it);
  C. H.8 length rule: normalize (||s|| = c2'||g~||) or clip (||s|| <= c2'||g~||), IBFGS only;
  D. number n_alpha of AF1 parameters (Laplace state solver).
Factors are varied one block at a time around the recommended preset."""
from __future__ import annotations

import itertools
import json

import pandas as pd

from common import base, executable, out_dir, sweep
from simopt_analysis.io import load_run

CASES = [(p, m, M) for M in (32, 64) for p in ("ode", "laplace") for m in ("igd", "ibfgs")]


def h12_violations(path) -> tuple[float, float]:
    r = load_run(path)
    zeta = r.config["step"]["zeta_value"]
    ratio = r.iterations["h12_ratio"].dropna()
    if ratio.empty:
        return float("nan"), float("nan")
    return float((ratio > zeta).mean()), float(ratio.max() / zeta)


def run(exe, study, cases, axes, check=False):
    out = []
    for prob, meth, M in cases:
        d = out_dir(f"e08_remaining/{study}/{prob}_{meth}_M{M}")
        cfg = calibrated(base(prob, meth, M, max_time=300))
        for combo in itertools.product(*axes.values()):
            params = dict(zip(axes.keys(), combo))
            row = sweep.run_one(exe, cfg, params, d)
            row.update(case=f"{prob}_{meth}_M{M}")
            if check:
                chk = dict(cfg)
                chk["output"] = {"fields": False, "every": "auto", "check_h12_every": 1}
                rc = sweep.run_one(exe, chk, params, d / "h12")
                row["h12_viol"], row["h12_max"] = h12_violations(rc["path"])
            out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(out_dir(f"e08_remaining/{study}") / "results.csv", index=False)
    keys = list(axes.keys())
    piv = df.pivot_table(index=keys, columns="case", values="seconds", aggfunc="first")
    piv["geomean"] = piv.prod(axis=1) ** (1.0 / piv.shape[1])
    if check:
        v = df.groupby(keys)[["h12_viol", "h12_max"]].max()
        piv = piv.join(v)
    conv = df.groupby(keys)["converged"].all()
    piv = piv.join(conv)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3g}".format):
        print(piv.sort_values("geomean").to_string(), flush=True)
    return df


if __name__ == "__main__":
    exe = executable()
    print("=== A: rho_R, rho_psi", flush=True)
    run(exe, "A_rho", CASES, {"oracle.rho_R": [0.1, 0.3, 0.6], "oracle.rho_psi": [0.1, 0.3, 0.6]})
    print("=== B: calibrated gamma", flush=True)
    for axes in ({"oracle.gamma.feedback_target": [0.25, 0.5, 0.75, 0.9]},
                 {"oracle.gamma.d_margin": [1.0, 2.0, 4.0]},
                 {"oracle.gamma.cost_split": ["measured", "equal"]}):
        run(exe, "B_" + next(iter(axes)).split(".")[-1], CASES, axes, check=True)
    print("=== C: H.8 length", flush=True)
    run(exe, "C_length", [c for c in CASES if c[1] == "ibfgs"], {"direction.h8.length": ["normalize", "clip"]})
    print("=== D: n_alpha", flush=True)
    run(exe, "D_nalpha", [("laplace", m, M) for M in (32, 64) for m in ("gd", "igd", "ibfgs")],
        {"problem.n_alpha": [3, 4, 5, 6, 8]})
