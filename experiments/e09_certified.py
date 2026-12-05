"""E09 - calibrated (probes + feedback) vs certified gamma (exact constants of the error bound,
H.12 by construction). Timed runs without checks; separate runs with output.check_h12_every = 1
measure the fraction of iterations with ||g~ - grad F|| > zeta ||grad F||."""
import pandas as pd

from common import base, executable, out_dir, sweep
from e08_remaining import h12_violations

CASES = [(p, m, M) for p in ("laplace",) for M in (32, 64) for m in ("igd", "ibfgs")]
GAMMAS = {"calibrated": None, "certified_measured": {"type": "certified", "cost_split": "measured"},
          "certified_equal": {"type": "certified", "cost_split": "equal"}}

if __name__ == "__main__":
    exe = executable()
    rows = []
    for prob, meth, M in CASES:
        d = out_dir(f"e09_certified/{prob}_{meth}_M{M}")
        for name, g in GAMMAS.items():
            cfg = base(prob, meth, M, max_time=300)
            if g is not None:
                safety = cfg_safety = None
                cfg["oracle"] = {"gamma": dict(g, zeta_safety=0.03 if meth == "igd" else 0.05)}
            row = sweep.run_one(exe, cfg, {}, d, tag=name)
            chk = dict(cfg)
            chk["output"] = {"fields": False, "every": "auto", "check_h12_every": 1}
            rc = sweep.run_one(exe, chk, {}, d / "h12", tag=name)
            row["h12_viol"], row["h12_max"] = h12_violations(rc["path"])
            row.update(case=f"{prob}_{meth}_M{M}", gamma=name)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir("e09_certified") / "results.csv", index=False)
    cols = ["case", "gamma", "converged", "iterations", "seconds", "state_s", "adjoint_s", "probe_s",
            "state_iters", "adjoint_iters", "h12_viol", "h12_max", "ref_grad_norm"]
    with pd.option_context("display.width", 250, "display.float_format", "{:.3g}".format):
        print(df[cols].to_string(index=False))
