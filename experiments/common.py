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


def base(problem: str, method: str, M: int, preset: str = "thesis", **extra) -> dict:
    cfg = {"preset": preset, "method": method, "problem": {"type": problem, "M": M},
           "output": {"fields": False, "every": 0}}
    cfg.update(extra)
    return cfg


__all__ = ["executable", "out_dir", "base", "sweep", "style", "ROOT"]
