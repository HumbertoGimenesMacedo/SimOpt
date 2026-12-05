"""Figure functions. Each returns a matplotlib Figure; save with ``style.save``."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

from . import style


def _markevery(n: int, count: int = 8):
    return max(1, n // count)


def _series_style(run, i):
    enc = style.encoding(run.method if run.config.get("label") is None else None, i)
    return enc


def convergence(runs, x: str = "iterations", y: str = "grad_norm", tol: float | None = None,
                width="single", ax=None):
    """Inexact gradient norm (or objective) vs iterations / wall time / state solves, log scale."""
    col = {"iterations": "k", "time": "elapsed", "solves": "state_solves"}[x]
    xlabel = {"iterations": "Iteration $k$", "time": "Wall time (s)",
              "solves": "Cumulative state solves"}[x]
    ylabel = {"grad_norm": r"$\|\widetilde{\nabla} F(z_k)\|$", "objective": r"$F(z_k)$"}[y]
    fig, ax = (ax.figure, ax) if ax is not None else style.figure(width)
    for i, r in enumerate(runs):
        it = r.iterations
        if it is None or it.empty:
            continue
        xs = it[col].to_numpy(dtype=float)
        if x == "solves":
            xs = np.cumsum(xs)
        if x == "iterations":
            xs = np.maximum(xs, 1)
        enc = _series_style(r, i)
        ax.plot(xs, it[y], label=r.label, color=enc["color"], linestyle=enc["linestyle"],
                marker=enc["marker"], markevery=_markevery(len(xs)), markersize=3.5,
                markerfacecolor="white", markeredgewidth=0.9)
    ax.set_xscale("log" if x != "time" or _span(runs, col) > 100 else "linear")
    ax.set_yscale("log")
    tol = tol if tol is not None else (runs[0].config["stop"]["grad_tol"] if runs and y == "grad_norm" else None)
    if tol:
        ax.axhline(tol, color=style.INK_MUTED, linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
        ax.annotate(r"$\varepsilon$", (1.0, tol), xycoords=("axes fraction", "data"),
                    xytext=(2, 0), textcoords="offset points", va="center", fontsize="small",
                    color=style.INK_MUTED)
    ax.yaxis.set_major_locator(LogLocator(numticks=8))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if len(runs) > 1:
        ax.legend(loc="best")
    return fig


def _span(runs, col):
    v = [r.iterations[col].max() / max(r.iterations[col].replace(0, np.nan).min(), 1e-12)
         for r in runs if r.iterations is not None and not r.iterations.empty]
    return max(v) if v else 1


def tolerances(run, width="single"):
    """Requested tolerances and attained residuals per iteration (ARTEA), state and adjoint."""
    it = run.iterations
    fig, axes = style.figure(width, aspect=1.0, nrows=2, sharex=True)
    k = np.maximum(it["k"], 1)
    for ax, tau, res, name in ((axes[0], "tau_R", "state_residual", "State"),
                               (axes[1], "tau_psi", "adjoint_residual", "Adjoint")):
        ax.plot(k, it[res], color=style.PALETTE[0], label="residual", linewidth=0.9)
        ax.plot(k, it[tau], color=style.PALETTE[1], linestyle="--", label=r"tolerance $\tau$", linewidth=0.9)
        ax.set_yscale("log")
        ax.set_ylabel(name)
    axes[0].legend(loc="best")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Iteration $k$")
    return fig


def cost_breakdown(runs, width="single"):
    """Total time split into state, adjoint, calibration probes and the rest, per run."""
    labels = [f"{r.label}" for r in runs]
    parts = {"State solves": [], "Adjoint solves": [], "Calibration": [], "Other": []}
    for r in runs:
        s = r.summary
        st, ad, pr = s["state_seconds"], s["adjoint_seconds"], s.get("probe_seconds", 0.0)
        parts["State solves"].append(st)
        parts["Adjoint solves"].append(ad)
        parts["Calibration"].append(pr)
        parts["Other"].append(max(0.0, s["seconds"] - st - ad - pr))
    fig, ax = style.figure(width, aspect=0.25 + 0.16 * len(runs))
    left = np.zeros(len(runs))
    colors = [style.PALETTE[0], style.PALETTE[5], style.PALETTE[4], "#bdbdbd"]
    for (name, vals), c in zip(parts.items(), colors):
        vals = np.asarray(vals)
        if not vals.any():
            continue
        ax.barh(labels, vals, left=left, color=c, label=name, height=0.6, edgecolor="white", linewidth=1.0)
        left += vals
    ax.invert_yaxis()
    ax.set_xlabel("Wall time (s)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.0, columnspacing=1.0)
    return fig


def solution(run, width="single"):
    """Final state with the measured targets: a curve for 1-D problems, a map for 2-D ones."""
    f = run.fields.get("u")
    m = run.measurements
    if f is None:
        raise ValueError(f"{run.path}: no field_u.csv (output.fields was false)")
    if not f.is_2d:
        fig, ax = style.figure(width)
        ax.plot(f.x, f.values, color=style.PALETTE[0], label="Optimized state $u(x; z^*)$")
        if m is not None:
            ax.plot(m["x"], m["target"], linestyle="none", marker="o", markersize=4,
                    markerfacecolor="white", markeredgecolor=style.PALETTE[1], markeredgewidth=1.0,
                    label="Measurements $u^*$")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$u$")
        ax.legend(loc="best")
        return fig
    fig, ax = style.figure(width, aspect=0.86)
    X, Y = np.meshgrid(f.x, f.x, indexing="ij")
    pcm = ax.pcolormesh(X, Y, f.values, shading="gouraud", cmap="cividis", rasterized=True)
    ax.contour(X, Y, f.values, levels=8, colors="white", linewidths=0.4, alpha=0.8)
    if m is not None:
        ax.plot(m["x"], m["y"], linestyle="none", marker="o", markersize=2.6, markerfacecolor="white",
                markeredgecolor=style.INK, markeredgewidth=0.5, label="Measured nodes")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.grid(False)
    cb = fig.colorbar(pcm, ax=ax, shrink=0.9, pad=0.02)
    cb.set_label("$u(x, y; z^*)$")
    cb.outline.set_linewidth(0.4)
    return fig


def sweep_heatmap(df, x: str, y: str, value: str = "seconds", fail_col: str = "converged",
                  log=True, width="single", cmap="viridis_r"):
    """Value of a 2-parameter sweep on a grid; failed runs are hatched (not coloured)."""
    piv = df.pivot_table(index=y, columns=x, values=value, aggfunc="median")
    ok = df.pivot_table(index=y, columns=x, values=fail_col, aggfunc="min").reindex_like(piv)
    fig, ax = style.figure(width, aspect=0.85)
    data = np.where(ok.to_numpy(dtype=float) > 0, piv.to_numpy(dtype=float), np.nan)
    norm = plt.matplotlib.colors.LogNorm() if log else None
    im = ax.imshow(data, origin="lower", aspect="auto", cmap=cmap, norm=norm)
    bad = ~(ok.to_numpy(dtype=float) > 0)
    for (r, c) in zip(*np.nonzero(bad)):
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, hatch="////",
                                   edgecolor=style.INK_MUTED, linewidth=0))
    ax.set_xticks(range(len(piv.columns)), [f"{v:g}" for v in piv.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(piv.index)), [f"{v:g}" for v in piv.index])
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(value)
    cb.outline.set_linewidth(0.4)
    return fig
