"""Per-incident results joined to the ground-truth fault log."""
from __future__ import annotations

import numpy as np
import pandas as pd


def incident_table(df: pd.DataFrame, score: np.ndarray, threshold: float, interval_s: float) -> pd.DataFrame:
    """One row per incident: machine, onset timestamp, warned (any alert in its horizon), lead_s."""
    y = df["y"].to_numpy() == 1
    pos = df.loc[y, ["machine", "timestamp", "steps_to_onset"]].copy()
    pos["alert"] = np.asarray(score)[y] >= threshold
    pos["onset"] = pos["timestamp"] + pd.to_timedelta(pos["steps_to_onset"] * interval_s, unit="s")
    keys = ["machine", "onset"]
    table = pos.groupby(keys).agg(warned=("alert", "any"), n_rows=("alert", "size")).reset_index()
    lead = (pos[pos["alert"]].groupby(keys)["steps_to_onset"].max() * interval_s).rename("lead_s").reset_index()
    return table.merge(lead, on=keys, how="left")


def attach_faults(incidents: pd.DataFrame, faults: pd.DataFrame, slack_s: float = 5.0) -> pd.DataFrame:
    """Label each incident with the injected fault that was active at its onset (else 'unmatched')."""
    kinds = []
    for _, inc in incidents.iterrows():
        f = faults[
            (faults["machine"] == inc["machine"])
            & (faults["start_ts"] <= inc["onset"])
            & (inc["onset"] <= faults["end_ts"] + pd.to_timedelta(slack_s, unit="s"))
        ]
        kinds.append(f["kind"].iloc[0] if len(f) else "unmatched")
    return incidents.assign(kind=kinds)


def by_fault_kind(incidents: pd.DataFrame, fpr: float | None = None) -> pd.DataFrame:
    """Recall per fault kind. With ``fpr`` given, adds ``chance_recall``: the share of incidents an
    alerter firing at random on that fraction of rows would warn about (assuming independent rows,
    which overstates chance for autocorrelated alerts, so it is a conservative yardstick)."""
    inc = incidents.copy()
    if fpr is not None:
        inc["chance"] = 1.0 - (1.0 - fpr) ** inc["n_rows"]
    grp = inc.groupby("kind")
    out = pd.DataFrame(
        {
            "incidents": grp.size(),
            "warned": grp["warned"].sum().astype(int),
            "recall": grp["warned"].mean(),
            "median_lead_s": grp["lead_s"].median(),
        }
    )
    if fpr is not None:
        out["chance_recall"] = grp["chance"].mean()
    return out.sort_values("incidents", ascending=False)
