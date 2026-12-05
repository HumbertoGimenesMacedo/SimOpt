"""Parameter sweeps through the ``simopt`` executable.

Runs are executed one at a time (timings stay comparable), each in its own run directory, and
a sweep can be resumed: a run whose run.json exists is not repeated."""
from __future__ import annotations

import itertools
import json
import subprocess
from pathlib import Path

import pandas as pd

from .io import load_run


def _fmt(v) -> str:
    return json.dumps(v)


def _name(params: dict) -> str:
    def short(v):
        return f"{v:g}" if isinstance(v, float) else str(v).replace("/", "-")
    return "__".join(f"{k.split('.')[-1]}={short(v)}" for k, v in params.items()) or "base"


def run_one(exe, base: dict, params: dict, out_dir, repeat: int = 0, timeout=None, quiet=True,
            tag: str | None = None) -> dict:
    """One run with ``params`` (dotted config keys) applied over ``base``; ``tag`` names the directory."""
    d = Path(out_dir) / ((tag or _name(params)) + (f"__r{repeat}" if repeat else ""))
    if not (d / "run.json").exists():
        cfg = Path(out_dir) / ".base.json"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(json.dumps(base))
        cmd = [str(exe), "run", str(cfg), "--out", str(d)]
        for k, v in params.items():
            cmd += ["--set", f"{k}={_fmt(v)}"]
        if quiet:
            cmd.append("--quiet")
        rc = subprocess.run(cmd, timeout=timeout, stdout=subprocess.DEVNULL if quiet else None).returncode
        if rc not in (0, 1):  # 1 = ran but did not converge (a result); 2/3 = configuration or runtime error
            raise RuntimeError(f"simopt failed with exit code {rc}: {' '.join(cmd)}")
    r = load_run(d)
    s = r.summary
    row = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in params.items()}
    row.update(tag=tag, repeat=repeat, path=str(d), stop=s["stop_reason"], converged=bool(s["converged"]),
               iterations=s["iterations"], seconds=s["seconds"], cpu_seconds=s.get("cpu_seconds"),
               state_solves=s["state_solves"], adjoint_solves=s["adjoint_solves"],
               state_iters=s["state_iters"], adjoint_iters=s["adjoint_iters"],
               state_s=s.get("state_seconds"), adjoint_s=s.get("adjoint_seconds"), probe_s=s.get("probe_seconds", 0.0),
               fallbacks=s["fallbacks"], uncertified=s["uncertified"], grad_norm=s["grad_norm"],
               ref_grad_norm=r.reference_grad_norm, objective=s["objective"])
    return row


def grid(exe, base: dict, axes: dict, out_dir, repeats: int = 1, **kw) -> pd.DataFrame:
    """Cartesian product of ``axes`` (dotted config keys -> list of values)."""
    keys = list(axes)
    rows = []
    for values in itertools.product(*(axes[k] for k in keys)):
        params = dict(zip(keys, values))
        for rep in range(repeats):
            rows.append(run_one(exe, base, params, out_dir, rep, **kw))
            print(_name(params), rows[-1]["stop"], f"{rows[-1]['seconds']:.3g}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(Path(out_dir) / "results.csv", index=False)
    return df
