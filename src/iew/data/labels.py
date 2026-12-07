"""Forecast-horizon labels for early warning.

Raw datasets mark *when an incident is happening*. Early warning needs the
question *"will an incident start within the next H minutes?"*, so we convert:

    y[t] = 1  if an incident onset occurs in (t, t + H]
    y[t] = 0  otherwise

Rows that fall inside an ongoing incident are flagged ``in_incident``: the
incident has already started, so they are not early-warning situations and are
normally excluded from training and evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def incident_runs(label: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Contiguous runs of label == 1 as half-open (start, end) positions."""
    lab = (np.asarray(label) == 1).astype(np.int8)
    if lab.size == 0:
        return []
    edges = np.diff(np.concatenate([[0], lab, [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_len]


def make_horizon_labels(label: np.ndarray, horizon: int, min_len: int = 1) -> pd.DataFrame:
    """Return ``y``, ``steps_to_onset`` and ``in_incident`` for each position.

    ``steps_to_onset`` is the distance to the next incident onset (NaN if none).
    """
    n = len(label)
    runs = incident_runs(label, min_len)
    onsets = np.array([s for s, _ in runs], dtype=np.int64)

    in_incident = np.zeros(n, dtype=bool)
    for start, end in runs:
        in_incident[start:end] = True

    steps = np.full(n, np.nan)
    if onsets.size:
        t = np.arange(n)
        nxt = np.searchsorted(onsets, t, side="right")  # first onset strictly after t
        has_next = nxt < onsets.size
        steps[has_next] = onsets[nxt[has_next]] - t[has_next]

    y = ((steps >= 1) & (steps <= horizon)).astype(np.int8)
    return pd.DataFrame(
        {"y": y, "steps_to_onset": steps.astype(np.float32), "in_incident": in_incident}
    )
