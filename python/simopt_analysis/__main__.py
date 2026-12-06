"""Command line: ``python -m simopt_analysis {summary,plot,animate} RUN_DIR...``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import figures, style
from .io import load_runs, summary_table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="simopt-analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary", help="table of run summaries")
    s.add_argument("runs", nargs="+")
    s.add_argument("--csv")
    p = sub.add_parser("plot", help="standard figures for a set of runs")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="figures")
    p.add_argument("--width", default="single")
    p.add_argument("--sans", action="store_true", help="sans-serif fonts (slides)")
    v = sub.add_parser("animate", help="video of a run written with output.snapshots > 0")
    v.add_argument("run")
    v.add_argument("--out", help="output path without extension (default RUN/animation)")
    v.add_argument("--seconds", type=float, default=12.0)
    v.add_argument("--fps", type=int, default=30)
    v.add_argument("--no-gif", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "animate":
        from .animate import animate
        for w in animate(a.run, a.out or Path(a.run) / "animation", seconds=a.seconds, fps=a.fps,
                         gif=not a.no_gif):
            print(w)
        return 0

    runs = load_runs(*a.runs)
    if not runs:
        print("no run directories found", file=sys.stderr)
        return 1
    if a.cmd == "summary":
        df = summary_table(runs)
        print(df.drop(columns=["path"]).to_string(index=False))
        if a.csv:
            df.to_csv(a.csv, index=False)
        return 0

    style.use(serif=not a.sans)
    out = Path(a.out)
    groups = {}
    for r in runs:
        groups.setdefault((r.problem, r.M), []).append(r)
    for rs in groups.values():
        rs.sort(key=lambda r: (style.METHOD_INDEX.get(r.method, 99), str(r.path)))
    written = []
    for (prob, M), rs in groups.items():
        stem = f"{prob}_M{M}"
        for x in ("iterations", "time"):
            written += style.save(figures.convergence(rs, x=x, width=a.width), out / f"{stem}_convergence_{x}")
        written += style.save(figures.cost_breakdown(rs, width=a.width), out / f"{stem}_cost")
        for r in rs:
            tag = f"{stem}_{r.method}"
            if r.fields:
                written += style.save(figures.solution(r, width=a.width), out / f"{tag}_solution")
            it = r.iterations
            if it is not None and it["tau_R"].notna().any() and it["tau_R"].nunique() > 1:
                written += style.save(figures.tolerances(r, width=a.width), out / f"{tag}_tolerances")
    import matplotlib.pyplot as plt
    plt.close("all")
    for w in written:
        print(w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
