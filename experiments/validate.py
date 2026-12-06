"""Validation: `thesis` vs `recommended` for every method, problem and M in {32, 64}.

    python experiments/validate.py            # runs (resumable), table, figures
Every run records the exact gradient norm at its final point, so a preset is credited only for
reaching ||grad F|| ~ eps, not ||g~|| <= eps. Results: $SIMOPT_RUNS/validation/."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, executable, style, sweep

sys.path.insert(0, str(ROOT / "python"))
from simopt_analysis.io import load_run  # noqa: E402

PROBLEMS = ("ode", "laplace")
METHODS = ("gd", "igd", "ibfgs")
SIZES = (32, 64)
PRESETS = ("thesis", "recommended")


def out_root() -> Path:
    d = Path(os.environ.get("SIMOPT_RUNS", ROOT / "runs")) / "validation"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_all(exe) -> pd.DataFrame:
    rows = []
    for preset in PRESETS:
        for prob in PROBLEMS:
            for M in SIZES:
                for meth in METHODS:
                    cfg = {"preset": preset, "method": meth, "problem": {"type": prob, "M": M},
                           "stop": {"max_time": 900}, "output": {"fields": True}}
                    row = sweep.run_one(exe, cfg, {}, out_root() / preset, tag=f"{prob}_{meth}_M{M}")
                    row.update(preset=preset, problem=prob, method=meth, M=M)
                    rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_root() / "results.csv", index=False)
    return df


def table(df: pd.DataFrame) -> pd.DataFrame:
    t = df.pivot_table(index=["problem", "M", "method"], columns="preset",
                       values=["seconds", "iterations", "ref_grad_norm"], aggfunc="first")
    t[("speedup", "")] = t[("seconds", "thesis")] / t[("seconds", "recommended")]
    order = {m: i for i, m in enumerate(METHODS)}
    t = t.sort_index(key=lambda s: s.map(order) if s.name == "method" else s)
    return t


def speedup_figure(df: pd.DataFrame):
    """Wall time per case, thesis vs recommended (dot plot, log scale, one row per case)."""
    style.use()
    cases = [(p, M, m) for p in PROBLEMS for M in SIZES for m in METHODS]
    fig, ax = style.figure("double", aspect=0.42)
    y = np.arange(len(cases))[::-1]
    get = lambda preset, c: df[(df.preset == preset) & (df.problem == c[0]) & (df.M == c[1]) &
                               (df.method == c[2])].seconds.iloc[0]
    th = np.array([get("thesis", c) for c in cases])
    rc = np.array([get("recommended", c) for c in cases])
    ax.hlines(y, rc, th, color=style.GRID, linewidth=2.0, zorder=1)
    ax.scatter(th, y, s=34, marker="o", facecolor="white", edgecolor=style.PALETTE[1], linewidth=1.2,
               label="thesis (Sec. 7.1)", zorder=3)
    ax.scatter(rc, y, s=34, marker="s", color=style.PALETTE[0], label="recommended", zorder=3)
    for yi, a, b in zip(y, th, rc):
        ax.annotate((f"{a / b:.0f}" if a / b >= 10 else f"{a / b:.1f}") + style.TIMES, (max(a, b), yi),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize="small",
                    color=style.INK_MUTED)
    ax.set_yticks(y, [f"{'ODE' if p == 'ode' else 'Laplace'}, $M = {M}$, {m.upper()}" for p, M, m in cases])
    ax.set_xscale("log")
    ax.set_xlabel(r"Wall time to $\left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\right\|_2 \leq 10^{-6}$ (s)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    return fig


def convergence_figure(prob: str, M: int):
    """Gradient norm vs wall time: colour = method, solid = recommended, dashed = thesis."""
    style.use()
    fig, ax = style.figure("single")
    for i, meth in enumerate(METHODS):
        for preset, ls in (("recommended", "-"), ("thesis", (0, (4, 2)))):
            r = load_run(out_root() / preset / f"{prob}_{meth}_M{M}")
            it = r.iterations
            if it is None or it.empty:
                continue
            enc = style.encoding(meth)
            t = np.maximum(it["elapsed"].to_numpy(float), 1e-4)
            ax.plot(t, it["grad_norm"], color=enc["color"], linestyle=ls, linewidth=1.0,
                    label=f"{meth.upper()} {preset}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(1e-6, color=style.INK_MUTED, linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
    ax.set_xlabel("Wall time (s)")
    ax.set_ylabel(style.GRAD_NORM)
    ax.legend(loc="upper right", fontsize="x-small", ncol=1)
    return fig


if __name__ == "__main__":
    df = run_all(executable())
    t = table(df)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(t.to_string())
    t.to_csv(out_root() / "table.csv")
    figs = out_root() / "figures"
    for w in style.save(speedup_figure(df), figs / "speedup"):
        print(w)
    for prob in PROBLEMS:
        for M in SIZES:
            for w in style.save(convergence_figure(prob, M), figs / f"{prob}_M{M}_convergence"):
                print(w)
