"""Test helpers: fake fleet recordings (same on-disk format as iew.sim.fleet) with optional drift."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from iew.sim.collector import FEATURE_COLUMNS, SLO_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SHIFTED = ("inflight", "cpu_pct", "db_pool_in_use", "req_rate")  # 4 of 11 metrics = 36%, above the 30% drift share


def write_recording(root, *, seed=0, n_ticks=2400, ref_s=400, shift=0.0, machines=("svc-1", "svc-2")):
    """Healthy noise around 10 with a ramp on `inflight` before each SLO violation.
    ``shift`` adds a constant to a few metrics, which is how we simulate data drift."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for m in machines:
        base = {c: rng.normal(10, 1, n_ticks) for c in FEATURE_COLUMNS}
        slo = np.zeros(n_ticks)
        for onset in range(ref_s + 150, n_ticks - 100, 150):
            base["inflight"][onset - 40 : onset] += np.linspace(0, 8, 40)
            slo[onset : onset + 25] = 1
        for c in SHIFTED:
            base[c] = base[c] + shift
        df = pd.DataFrame({"tick": np.arange(n_ticks), **base})
        df["slo_p95"], df["slo_err"], df["slo_violation"] = 0.1, 0.0, slo
        df.to_csv(root / f"{m}.csv", index=False)
    pd.DataFrame(columns=["machine", "kind", "start_s", "ramp_s", "hold_s", "end_s"]).to_csv(root / "faults.csv", index=False)
    (root / "meta.json").write_text(json.dumps({
        "machines": list(machines), "tick_s": 1.0, "ref_s": ref_s, "duration_s": n_ticks,
        "feature_columns": FEATURE_COLUMNS, "slo_columns": SLO_COLUMNS,
    }))
    return root


def write_sim_config(path, processed_dir, raw_dir="unused"):
    cfg = {
        "data": {"source": "sim", "raw_dir": str(raw_dir), "processed_dir": str(processed_dir), "sample_interval_s": 1},
        "labels": {"horizon_min": 30, "min_incident_len": 3},
        "features": {"windows": [5, 15, 60]},
        "split": {"train_frac": 0.6, "val_frac": 0.2},
    }
    Path(path).write_text(yaml.safe_dump(cfg))
    return Path(path)
