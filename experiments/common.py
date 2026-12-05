"""Shared setup for the parameter studies: locate the executable and the output root.

Every study runs the `simopt` executable through simopt_analysis.sweep (sequential runs, resumable)
and writes runs/experiments/<study>/results.csv plus figures in runs/experiments/<study>/."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from simopt_analysis import sweep, style  # noqa: E402


def executable() -> Path:
    env = os.environ.get("SIMOPT_EXE")
    if env:
        return Path(env)
    for cand in (ROOT / "build/release/simopt", ROOT / "build/native/simopt"):
        for p in (cand, cand.with_suffix(".exe")):
            if p.exists():
                return p
    found = shutil.which("simopt")
    if not found:
        raise SystemExit("simopt executable not found: build it or set SIMOPT_EXE")
    return Path(found)


def out_dir(study: str) -> Path:
    d = Path(os.environ.get("SIMOPT_RUNS", ROOT / "runs")) / "experiments" / study
    d.mkdir(parents=True, exist_ok=True)
    return d


def base(problem: str, method: str, M: int, preset: str = "recommended", max_time: float = 120.0,
         **extra) -> dict:
    """Study configuration: the preset plus overrides; runs longer than max_time count as failures."""
    cfg = {"preset": preset, "method": method, "problem": {"type": problem, "M": M},
           "stop": {"max_time": max_time}, "output": {"fields": False, "every": 0}}
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def calibrated(cfg: dict) -> dict:
    """The `recommended` preset as it was for E02-E08 (calibrated gamma; IBFGS c1' = 0.4), so those
    studies reproduce what docs/PARAMETERS.md reports. Since E09 the preset uses certified gamma."""
    meth = cfg["method"]
    if meth == "igd":
        g = {"type": "calibrated", "zeta_safety": 0.03, "first_probe_gap": 1, "cost_split": "measured"}
    elif meth == "ibfgs":
        g = {"type": "calibrated", "zeta_safety": 0.05, "cost_split": "measured"}
        cfg.setdefault("direction", {}).setdefault("h8", {}).setdefault("c1p", 0.4)
    else:
        return cfg
    cfg.setdefault("oracle", {})["gamma"] = g
    return cfg


def report(df, keys, extra=("stop", "iterations", "seconds", "fallbacks", "ref_grad_norm")):
    cols = [c for c in list(keys) + list(extra) if c in df.columns]
    ok = df[df.converged] if "converged" in df else df
    print(df[cols].sort_values("seconds").to_string(index=False))
    if len(ok):
        print("best:", ok.sort_values("seconds").iloc[0][list(keys)].to_dict(), flush=True)


__all__ = ["executable", "out_dir", "base", "calibrated", "report", "sweep", "style", "ROOT"]
