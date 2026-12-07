"""Loader for data recorded by ``iew.sim.fleet`` (our own instrumented fleet).

Raw files: ``<raw_dir>/<machine>.csv`` (one row per tick), ``meta.json``, ``faults.csv``.

The incident label is the service's own SLO violation (p95 latency or error ratio), not the
injected fault window: it marks when *users are actually affected*. The SLO columns define the
label and are dropped from the model inputs. Short flaps in the SLO signal are merged by
``close_gaps`` so one degradation counts as one incident.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .smd import START


def close_gaps(label: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill runs of zeros no longer than ``max_gap`` that sit between two runs of ones."""
    lab = (np.asarray(label) > 0).astype(np.int8).copy()
    if max_gap <= 0 or lab.sum() == 0:
        return lab
    edges = np.diff(np.concatenate([[1], lab, [1]]))  # treat both ends as "1" so edge gaps stay open
    zero_starts = np.flatnonzero(edges == -1)
    zero_ends = np.flatnonzero(edges == 1)
    n = len(lab)
    for s, e in zip(zero_starts, zero_ends):
        if s > 0 and e < n and (e - s) <= max_gap:
            lab[s:e] = 1
    return lab


def read_meta(raw_dir: str | Path) -> dict:
    path = Path(raw_dir) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; record data with: python -m iew.sim.fleet --out {raw_dir}")
    return json.loads(path.read_text())


def list_machines(raw_dir: str | Path) -> list[str]:
    root = Path(raw_dir)
    if not (root / "meta.json").exists():
        return []
    return [m for m in read_meta(root)["machines"] if (root / f"{m}.csv").exists()]


def load_machine(raw_dir: str | Path, machine: str, interval_s: int = 1, close_gap: int = 3) -> pd.DataFrame:
    meta = read_meta(raw_dir)
    if float(meta["tick_s"]) != float(interval_s):
        raise ValueError(f"data.sample_interval_s={interval_s} but the recording used tick_s={meta['tick_s']}")
    df = pd.read_csv(Path(raw_dir) / f"{machine}.csv")
    ticks = df["tick"].to_numpy()
    slo = df["slo_violation"].fillna(0).to_numpy()
    label = close_gaps(slo, close_gap)
    features = [c for c in meta["feature_columns"]]
    head = pd.DataFrame(
        {
            "machine": machine,
            "machine_group": 1,
            "timestamp": START + pd.to_timedelta(ticks * float(meta["tick_s"]), unit="s"),
            "segment": np.where(ticks * float(meta["tick_s"]) < float(meta["ref_s"]), "normal_ref", "labelled"),
            "label": label,
        }
    )
    return pd.concat([head, df[features].astype(np.float32)], axis=1)


def load_faults(raw_dir: str | Path) -> pd.DataFrame:
    """Ground-truth fault log with absolute timestamps (for per-fault-type evaluation)."""
    faults = pd.read_csv(Path(raw_dir) / "faults.csv")
    for col in ("start_s", "end_s"):
        faults[col.replace("_s", "_ts")] = START + pd.to_timedelta(faults[col], unit="s")
    return faults
