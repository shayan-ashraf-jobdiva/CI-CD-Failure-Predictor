#!/usr/bin/env python
"""Does the raw data contain warning signal *before* incidents, or only during them?

Uses per-machine z-scores (fitted on the incident-free first half) and reports:
  1. how well the max |z| detects an incident already in progress (ROC-AUC per machine);
  2. the mean max |z| as a function of minutes until the next incident onset.

If (2) is flat, no model can forecast incidents from these features, whatever the algorithm.

    python scripts/diagnose_precursors.py --raw-dir data/raw/smd
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from iew.data.labels import incident_runs, make_horizon_labels  # noqa: E402
from iew.data.smd import list_machines, load_machine  # noqa: E402

BUCKETS = [(1, 3), (4, 6), (7, 10), (11, 30), (31, 120)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw/smd")
    ap.add_argument("--horizon", type=int, default=10)
    args = ap.parse_args()

    aucs, lengths, rows = [], [], []
    for machine in list_machines(args.raw_dir):
        df = load_machine(args.raw_dir, machine)
        x = df.filter(regex=r"^m\d\d$").to_numpy(np.float64)
        ref = x[(df["segment"] == "normal_ref").to_numpy()]
        z = np.clip(np.abs((x - ref.mean(0)) / np.maximum(ref.std(0), 1e-6)), 0, 10).max(1)
        lab = df["label"].to_numpy()
        labelled = (df["segment"] == "labelled").to_numpy()
        if lab[labelled].sum() and (lab[labelled] == 0).sum():
            aucs.append(roc_auc_score(lab[labelled], z[labelled]))
        lengths += [e - s for s, e in incident_runs(lab)]
        h = make_horizon_labels(lab, args.horizon)
        steps, inside = h["steps_to_onset"].to_numpy(), h["in_incident"].to_numpy()
        for lo, hi in BUCKETS:
            sel = labelled & ~inside & (steps >= lo) & (steps <= hi)
            if sel.any():
                rows.append((f"{lo}-{hi}", z[sel].mean()))
        far = labelled & ~inside & (np.isnan(steps) | (steps > 120))
        rows.append((">120", z[far].mean()))

    print(f"Incidents: {len(lengths)}; median length {np.median(lengths):.0f} min")
    print(
        f"Detecting an ongoing incident, ROC-AUC per machine: median {np.median(aucs):.2f} "
        f"(IQR {np.percentile(aucs, 25):.2f}-{np.percentile(aucs, 75):.2f}, n={len(aucs)})"
    )
    table = pd.DataFrame(rows, columns=["minutes_to_next_onset", "mean_max_abs_z"])
    print("\nMean max|z| by minutes to the next onset (outside incidents):")
    print(table.groupby("minutes_to_next_onset", sort=False).mean().round(2).to_string())


if __name__ == "__main__":
    main()
