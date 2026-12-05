"""Readers for the files written by ``simopt run`` (schema_version 1)."""
from __future__ import annotations

import glob
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1


@dataclass
class Field:
    """Discrete state field. ``values[c, r]``: column c (x index), row r (y index)."""
    name: str
    x: np.ndarray
    values: np.ndarray

    @property
    def is_2d(self) -> bool:
        return self.values.ndim == 2 and self.values.shape[0] > 1


@dataclass
class Run:
    path: Path
    record: dict
    iterations: Optional[pd.DataFrame] = None
    measurements: Optional[pd.DataFrame] = None
    fields: dict = field(default_factory=dict)

    # convenient accessors -------------------------------------------------------------
    @property
    def config(self) -> dict:
        return self.record["config"]

    @property
    def summary(self) -> dict:
        return self.record["summary"]

    @property
    def method(self) -> str:
        return self.config["method"]

    @property
    def problem(self) -> str:
        return self.config["problem"]["type"]

    @property
    def M(self) -> int:
        return int(self.config["problem"]["M"])

    @property
    def label(self) -> str:
        return self.config.get("label") or self.method.upper()

    @property
    def reference_grad_norm(self) -> float:
        return float(self.record.get("reference", {}).get("grad_norm", np.nan))

    def __repr__(self) -> str:
        s = self.summary
        return (f"Run({self.problem} {self.method} M={self.M}: {s['stop_reason']}, "
                f"{s['iterations']} it, {s['seconds']:.3g} s)")


def _read_field(path: Path) -> Field:
    with open(path) as f:
        header = f.readline()
        x = np.array([float(v) for v in f.readline().split(",")])
        values = np.loadtxt(f, delimiter=",", ndmin=2)
    m = re.search(r"rows=(\d+)\s+cols=(\d+)", header)
    if m and int(m.group(2)) == 1:
        values = values.reshape(-1)
    return Field(name=path.stem[len("field_"):], x=x, values=values)


def load_run(path) -> Run:
    path = Path(path)
    with open(path / "run.json") as f:
        record = json.load(f)
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported schema_version {record.get('schema_version')}")
    run = Run(path=path, record=record)
    if (path / "iterations.csv").exists():
        run.iterations = pd.read_csv(path / "iterations.csv")
    if (path / "measurements.csv").exists():
        run.measurements = pd.read_csv(path / "measurements.csv")
    for fp in sorted(path.glob("field_*.csv")):
        fl = _read_field(fp)
        run.fields[fl.name] = fl
    return run


def load_runs(*patterns) -> list[Run]:
    """Load every run directory matching the glob patterns (directories containing run.json)."""
    dirs = []
    for p in patterns:
        for d in sorted(glob.glob(str(p))):
            if (Path(d) / "run.json").exists():
                dirs.append(d)
    return [load_run(d) for d in dirs]


def summary_table(runs) -> pd.DataFrame:
    rows = []
    for r in runs:
        s = r.summary
        rows.append(dict(path=str(r.path), problem=r.problem, method=r.method, M=r.M,
                         stop=s["stop_reason"], iterations=s["iterations"], seconds=s["seconds"],
                         state_solves=s["state_solves"], adjoint_solves=s["adjoint_solves"],
                         state_iters=s["state_iters"], adjoint_iters=s["adjoint_iters"],
                         fallbacks=s["fallbacks"], uncertified=s["uncertified"],
                         grad_norm=s["grad_norm"], ref_grad_norm=r.reference_grad_norm,
                         objective=s["objective"]))
    return pd.DataFrame(rows)
