"""Column conventions shared across the data layer."""
from __future__ import annotations

import pandas as pd

# Non-metric columns of a raw per-machine frame.
META_COLS = ["machine", "machine_group", "timestamp", "segment", "label"]
SEGMENTS = ("normal_ref", "labelled")


def metric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS]
