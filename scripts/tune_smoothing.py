#!/usr/bin/env python
"""Pick alert-smoothing settings (k of n, cooldown) on VALIDATION, then report them on TEST.

The raw alert flickers; smoothing trades a little lead time for far fewer false alarms. Selection rule:
among settings that still warn about at least --min-incident-recall of validation incidents, take the
lowest false-positive rate (ties: more lead time). The chosen setting is written to configs/smoothing.yaml
and applied by the API through ALERT_K / ALERT_N / ALERT_COOLDOWN.

    python scripts/tune_smoothing.py --dataset data/processed/<id> --bundle models/champion.joblib
"""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from iew.data.build import load_manifest, load_split  # noqa: E402
from iew.models.bundle import IncidentModel  # noqa: E402
from iew.serve.smoothing import SmoothingConfig, smooth_series  # noqa: E402
from iew.sim.analysis import incident_table  # noqa: E402


def evaluate_setting(df: pd.DataFrame, raw_alert: np.ndarray, cfg: SmoothingConfig, interval_s: float) -> dict:
    """Smooth per machine over the time-ordered rows, then score recall/lead per incident and the FPR."""
    alert = np.zeros(len(df), dtype=bool)
    for _, idx in df.groupby("machine").indices.items():
        order = idx[np.argsort(df["timestamp"].to_numpy()[idx])]
        alert[order] = smooth_series(raw_alert[order], cfg)
    inc = incident_table(df, alert.astype(float), 0.5, interval_s)
    neg = df["y"].to_numpy() == 0
    return {"incident_recall": float(inc["warned"].mean()), "median_lead_s": float(inc["lead_s"].median()),
            "fpr": float(alert[neg].mean()), "n_incidents": len(inc)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--bundle", default="models/champion.joblib")
    ap.add_argument("--min-incident-recall", type=float, default=0.9)
    ap.add_argument("--out", default="configs/smoothing.yaml")
    args = ap.parse_args()

    model = IncidentModel.load(args.bundle)
    interval_s = load_manifest(args.dataset)["config"]["data"]["sample_interval_s"]
    val, test = load_split(args.dataset, "val"), load_split(args.dataset, "test")
    raw = {"val": model.score(val) >= model.threshold, "test": model.score(test) >= model.threshold}

    grid = [SmoothingConfig(k, n, c) for n, k, c in itertools.product((1, 3, 5, 8), (1, 2, 3, 4, 5), (0, 3, 6)) if k <= n]
    rows = []
    for cfg in grid:
        v = evaluate_setting(val, raw["val"], cfg, interval_s)
        t = evaluate_setting(test, raw["test"], cfg, interval_s)
        rows.append({**cfg.to_dict(), **{f"val_{k}": x for k, x in v.items()}, **{f"test_{k}": x for k, x in t.items()}})
    table = pd.DataFrame(rows)
    ok = table[table["val_incident_recall"] >= args.min_incident_recall]
    best = (ok if len(ok) else table).sort_values(["val_fpr", "val_median_lead_s"], ascending=[True, False]).iloc[0]
    chosen = SmoothingConfig(int(best["k"]), int(best["n"]), int(best["cooldown"]))

    show = table[(table["n"] == 1) | ((table["k"] == chosen.k) & (table["n"] == chosen.n)) | (table.index == best.name)]
    cols = ["k", "n", "cooldown", "val_fpr", "val_incident_recall", "val_median_lead_s", "test_fpr", "test_incident_recall", "test_median_lead_s"]
    print(show[cols].round(3).to_string(index=False))
    base = table[(table["k"] == 1) & (table["n"] == 1) & (table["cooldown"] == 0)].iloc[0]
    print(f"\nChosen on validation: k={chosen.k} of n={chosen.n}, cooldown={chosen.cooldown}")
    print(f"  test FPR {base['test_fpr']:.2f} -> {best['test_fpr']:.2f}; incident recall {base['test_incident_recall']:.2f} -> "
          f"{best['test_incident_recall']:.2f}; median lead {base['test_median_lead_s']:.0f}s -> {best['test_median_lead_s']:.0f}s")
    Path(args.out).write_text(yaml.safe_dump({**chosen.to_dict(), "note": "chosen on validation by scripts/tune_smoothing.py"}))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
