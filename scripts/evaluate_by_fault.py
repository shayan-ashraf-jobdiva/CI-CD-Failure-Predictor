#!/usr/bin/env python
"""Which kinds of incidents does the model warn about? (needs the 'sim' dataset + fault log)

    python scripts/evaluate_by_fault.py --dataset data/processed/<id> --bundle models/<model>.joblib
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from iew.data.build import load_manifest, load_split  # noqa: E402
from iew.data.sim import load_faults  # noqa: E402
from iew.models.bundle import IncidentModel  # noqa: E402
from iew.sim.analysis import attach_faults, by_fault_kind, incident_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--raw-dir", default="data/raw/sim")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--max-fpr", type=float, default=None,
                    help="alert threshold = this false-positive rate on validation (default: the bundle's own threshold)")
    args = ap.parse_args()

    manifest = load_manifest(args.dataset)
    interval_s = manifest["config"]["data"]["sample_interval_s"]
    model = IncidentModel.load(args.bundle)
    df = load_split(args.dataset, args.split)
    scores = model.score(df)
    threshold = model.threshold
    if args.max_fpr is not None:
        val = load_split(args.dataset, "val")
        neg = model.score(val)[val["y"].to_numpy() == 0]
        threshold = float(np.quantile(neg, 1.0 - args.max_fpr))
    fpr = float((scores[df["y"].to_numpy() == 0] >= threshold).mean())
    inc = attach_faults(incident_table(df, scores, threshold, interval_s), load_faults(args.raw_dir))
    pd.set_option("display.width", 100)
    print(f"{model.name} on '{args.split}' split (threshold {threshold:.4g}, horizon {model.horizon_min} ticks, "
          f"test false-positive rate {fpr:.1%})\n")
    print(by_fault_kind(inc, fpr).round(2).to_string())
    total = inc["warned"].agg(["sum", "count"])
    print(f"\nAll incidents: {int(total['sum'])}/{int(total['count'])} warned")


if __name__ == "__main__":
    main()
