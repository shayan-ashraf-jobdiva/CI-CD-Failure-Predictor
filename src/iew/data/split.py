"""Time-ordered train/val/test split with purge gaps.

Labels look ``horizon`` steps into the future, so the last ``horizon`` rows of a
split would carry information about the next split. We drop those rows (the
"purge gap"), and also the last ``horizon`` rows of the series, whose labels
cannot be known yet.

Layout along one machine's timeline (positions):

    [ normal_ref | train | gap | val | gap | test | gap ]
      "reference"                                (gap = "purged")

Only the labelled segment is split by fraction; the normal_ref segment is kept
as a separate ``reference`` split (all negatives, useful for unsupervised models
and drift baselines).
"""
from __future__ import annotations

import numpy as np

SPLITS = ("reference", "train", "val", "test")


def assign_splits(
    n: int, labelled_start: int, horizon: int, train_frac: float, val_frac: float
) -> np.ndarray:
    """Return an array of split names ('purged' for dropped rows) of length n."""
    if not (0 < train_frac and 0 < val_frac and train_frac + val_frac < 1):
        raise ValueError("fractions must be > 0 with train_frac + val_frac < 1")
    if not 0 <= labelled_start <= n:
        raise ValueError("labelled_start out of range")

    m = n - labelled_start
    c1 = labelled_start + int(m * train_frac)
    c2 = labelled_start + int(m * (train_frac + val_frac))

    out = np.full(n, "purged", dtype=object)
    out[: max(labelled_start - horizon, 0)] = "reference"
    out[labelled_start : max(c1 - horizon, labelled_start)] = "train"
    out[c1 : max(c2 - horizon, c1)] = "val"
    out[c2 : max(n - horizon, c2)] = "test"
    return out
