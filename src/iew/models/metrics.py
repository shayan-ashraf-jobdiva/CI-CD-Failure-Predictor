"""Evaluation for early warning: row-level ranking metrics plus incident-level operations metrics.

Row-level metrics (PR-AUC, recall at a fixed precision) are computed on scores.
Incident-level metrics need a threshold (the alert rule) and answer the questions an
on-call team actually asks:

  * What fraction of incidents were warned about before they started?
  * How many seconds of notice did we get?
  * How many false alarms per machine-day?
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Average precision. NaN if the split has no positives."""
    return float(average_precision_score(y, score)) if np.sum(y) > 0 else float("nan")


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    if np.sum(y) == 0 or np.sum(y) == len(y):
        return float("nan")
    return float(roc_auc_score(y, score))


def recall_at_precision(y: np.ndarray, score: np.ndarray, min_precision: float) -> float:
    """Highest recall achievable with precision >= min_precision (0.0 if never reached)."""
    if np.sum(y) == 0:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y, score)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def threshold_for_precision(y: np.ndarray, score: np.ndarray, min_precision: float) -> float:
    """Threshold with max recall subject to precision >= min_precision.

    Falls back to the best-F1 threshold when the precision target is unreachable, and to the
    maximum score if there are no positives at all (i.e. alert on nothing).
    """
    if np.sum(y) == 0:
        return float(np.max(score)) + 1.0
    precision, recall, thresholds = precision_recall_curve(y, score)
    precision, recall = precision[:-1], recall[:-1]  # align with thresholds
    ok = precision >= min_precision
    if ok.any():
        idx = np.flatnonzero(ok)
        return float(thresholds[idx[np.argmax(recall[idx])]])
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


@dataclass
class IncidentReport:
    n_incidents: int
    n_warned: int
    incident_recall: float
    median_lead_s: float
    false_alarms_per_machine_day: float
    row_precision: float
    row_recall: float
    false_positive_rate: float  # share of non-pre-incident rows that alert (comparable across datasets)

    def as_dict(self, prefix: str = "") -> dict[str, float]:
        return {f"{prefix}{k}": v for k, v in self.__dict__.items()}


def incident_report(
    df: pd.DataFrame,
    score: np.ndarray,
    threshold: float,
    *,
    interval_s: int = 60,
    stride: int = 1,
) -> IncidentReport:
    """Operational metrics at a given alert threshold.

    An incident is identified by (machine, onset time) taken from the positive rows. It counts
    as *warned* if at least one row in its pre-incident horizon alerted; lead time is the
    earliest such alert's distance to the onset. A false alarm is an alerting row whose horizon
    contains no onset. Rows are subsampled by ``stride`` minutes, so one alerting row stands for
    ``stride`` minutes of observation.
    """
    alert = np.asarray(score) >= threshold
    y = df["y"].to_numpy() == 1

    pos = df.loc[y, ["machine", "steps_to_onset"]].copy()
    pos["alert"] = alert[y]
    pos["onset"] = df.loc[y, "timestamp"] + pd.to_timedelta(pos["steps_to_onset"] * interval_s, unit="s")
    groups = pos.groupby(["machine", "onset"])
    n_inc = groups.ngroups
    warned = groups["alert"].any()
    lead = pos[pos["alert"]].groupby(["machine", "onset"])["steps_to_onset"].max()

    neg = ~y
    fp = int(np.sum(alert & neg))
    tp = int(np.sum(alert & y))
    neg_minutes = float(np.sum(neg)) * stride * interval_s / 60.0
    machine_days = neg_minutes / 1440.0

    return IncidentReport(
        n_incidents=int(n_inc),
        n_warned=int(warned.sum()) if n_inc else 0,
        incident_recall=float(warned.mean()) if n_inc else float("nan"),
        median_lead_s=float(lead.median() * interval_s) if len(lead) else float("nan"),
        false_alarms_per_machine_day=fp / machine_days if machine_days > 0 else float("nan"),
        row_precision=tp / (tp + fp) if (tp + fp) else float("nan"),
        row_recall=tp / int(y.sum()) if y.sum() else float("nan"),
        false_positive_rate=fp / int(neg.sum()) if neg.sum() else float("nan"),
    )


def evaluate(
    df: pd.DataFrame,
    score: np.ndarray,
    threshold: float,
    *,
    min_precision: float,
    interval_s: int = 60,
    stride: int = 1,
) -> dict[str, float]:
    y = df["y"].to_numpy()
    out = {
        "pr_auc": pr_auc(y, score),
        "roc_auc": roc_auc(y, score),
        f"recall_at_p{int(min_precision * 100)}": recall_at_precision(y, score, min_precision),
        "positive_rate": float(np.mean(y)),
        "threshold": float(threshold),
    }
    out.update(incident_report(df, score, threshold, interval_s=interval_s, stride=stride).as_dict())
    return out
