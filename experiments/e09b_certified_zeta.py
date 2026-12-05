"""E09b - zeta for the certified gamma (the trade-off of E04/E05 moves: with exact constants the
actual error stays well below zeta, so a larger zeta may pay)."""
import pandas as pd

from common import base, executable, out_dir, sweep

ZETAS = {"igd": [0.03, 0.1, 0.2, 0.3, 0.5], "ibfgs": [0.05, 0.2, 0.5, 0.8]}

if __name__ == "__main__":
    exe = executable()
    rows = []
    for M in (32, 64):
        for meth, zs in ZETAS.items():
            d = out_dir(f"e09b_certified_zeta/laplace_{meth}_M{M}")
            for zs_ in zs:
                cfg = base("laplace", meth, M, max_time=300)
                cfg["oracle"] = {"gamma": {"type": "certified", "zeta_safety": zs_, "cost_split": "measured"}}
                row = sweep.run_one(exe, cfg, {}, d, tag=f"zeta_safety={zs_:g}")
                row.update(case=f"laplace_{meth}_M{M}", zeta_safety=zs_)
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir("e09b_certified_zeta") / "results.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(df.pivot_table(index="zeta_safety", columns="case", values="seconds").to_string())
        print(df.pivot_table(index="zeta_safety", columns="case", values="ref_grad_norm").to_string())
