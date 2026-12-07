"""Causal rolling-window features.

Every feature at time t uses only observations at or before t, so it is
computable in production at the moment the prediction is requested. Features
must be built per machine (never across machine boundaries).

Per metric ``m`` and window ``w`` (minutes):
    m                raw value
    m__mean_{w}      rolling mean
    m__std_{w}       rolling standard deviation
    m__delta_{w}     change versus w minutes ago (trend)
    m__dev_{w}       deviation from the rolling mean (level shift)
"""
from __future__ import annotations

from typing import Iterable

import pandas as pd

from .schema import metric_columns


def feature_names(metrics: list[str], windows: Iterable[int]) -> list[str]:
    names = list(metrics)
    for w in windows:
        for kind in ("mean", "std", "delta", "dev"):
            names.extend(f"{m}__{kind}_{w}" for m in metrics)
    return names


def build_features(df: pd.DataFrame, windows: Iterable[int]) -> pd.DataFrame:
    """Rolling features for ONE machine, aligned to ``df.index``.

    The first ``max(windows)`` rows contain NaN (warm-up) and should be dropped.
    """
    windows = tuple(windows)
    metrics = metric_columns(df)
    x = df[metrics].astype("float64")

    parts = [x]
    for w in windows:
        mean = x.rolling(w, min_periods=w).mean()
        std = x.rolling(w, min_periods=w).std()
        delta = x - x.shift(w)
        dev = x - mean
        parts += [
            mean.add_suffix(f"__mean_{w}"),
            std.add_suffix(f"__std_{w}"),
            delta.add_suffix(f"__delta_{w}"),
            dev.add_suffix(f"__dev_{w}"),
        ]
    out = pd.concat(parts, axis=1).astype("float32")
    out.index = df.index
    return out
