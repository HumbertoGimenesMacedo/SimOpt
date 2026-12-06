"""E10 - implementation choices that leave the method unchanged, measured on full runs of the
`recommended` preset:

  reorth   GMRES Arnoldi with CGS2 always vs selective re-orthogonalization (second pass only when
           the first cancelled more than 1 - 1/sqrt(2) of the norm). Laplace only (GMRES solves
           its adjoint).
  builds   the portable release build against builds for a wider instruction set, on every case
           of the validation set: SIMOPT_BUILDS="v3=build/v3/simopt;native=build/native/simopt"
           (-DSIMOPT_ARCH=x86-64-v3 for AVX2 + FMA; -DSIMOPT_NATIVE=ON for the build machine).

Variants are interleaved within each repeat, so drift of the machine affects them alike.

    python experiments/e10_kernels.py reorth [repeats]
    SIMOPT_BUILDS="v3=build/v3/simopt;native=build/native/simopt" python experiments/e10_kernels.py builds [repeats]"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

from common import base, executable, out_dir, sweep

CASES = [(p, m, M) for p in ("ode", "laplace") for M in (32, 64) for m in ("gd", "igd", "ibfgs")]


def interleaved(variants: dict, cases, repeats: int, root: Path) -> pd.DataFrame:
    """variants: name -> (exe, config overrides of the problem block)."""
    rows = []
    for r in range(repeats):
        for prob, meth, M in cases:
            for name, (exe, prob_over) in variants.items():
                cfg = base(prob, meth, M, max_time=600)
                cfg["problem"].update(prob_over)
                row = sweep.run_one(exe, cfg, {}, root / name, repeat=r, tag=f"{prob}_{meth}_M{M}")
                row.update(variant=name, problem=prob, method=meth, M=M)
                rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, ref: str, alts) -> pd.DataFrame:
    """Median seconds and iterations per variant, and the speed-up of each alternative over ref."""
    g = df.groupby(["problem", "method", "M", "variant"]).agg(
        seconds=("seconds", "median"), iterations=("iterations", "median")).unstack("variant")
    cols = {f"{ref} s": g["seconds"][ref]}
    for a in alts:
        cols[f"{a} s"] = g["seconds"][a]
        cols[f"{a} x"] = g["seconds"][ref] / g["seconds"][a]
    cols[f"{ref} it"] = g["iterations"][ref]
    for a in alts:
        cols[f"{a} it"] = g["iterations"][a]
    return pd.DataFrame(cols).reset_index()


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "reorth"
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    exe = executable()
    root = out_dir(f"e10_kernels/{what}")
    if what == "reorth":
        cases = [c for c in CASES if c[0] == "laplace"]
        df = interleaved({"always": (exe, {"gmres_reorth": "always"}),
                          "selective": (exe, {"gmres_reorth": "selective"})}, cases, repeats, root)
        s = summarize(df, "always", ["selective"])
    elif what == "builds":
        spec = os.environ.get("SIMOPT_BUILDS", "")
        builds = dict(item.split("=", 1) for item in spec.split(";") if "=" in item)
        if not builds:
            raise SystemExit('set SIMOPT_BUILDS="name=path;name=path"')
        variants = {"portable": (exe, {})}
        variants.update({k: (Path(v), {}) for k, v in builds.items()})
        df = interleaved(variants, CASES, repeats, root)
        s = summarize(df, "portable", list(builds))
    else:
        raise SystemExit("usage: e10_kernels.py reorth|builds [repeats]")
    df.to_csv(root / "results.csv", index=False)
    s.to_csv(root / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()
