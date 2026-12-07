"""Data validation for raw per-machine frames (runs before any feature building)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .schema import META_COLS, SEGMENTS, metric_columns


class DataValidationError(ValueError):
    pass


@dataclass
class ValidationReport:
    machine: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_failed(self) -> None:
        if self.errors:
            raise DataValidationError(f"{self.machine}: " + "; ".join(self.errors))


def validate_raw(
    df: pd.DataFrame,
    *,
    machine: str | None = None,
    max_nan_frac: float = 0.05,
    interval_s: int = 60,
    min_rows: int = 500,
) -> ValidationReport:
    name = machine or (str(df["machine"].iloc[0]) if "machine" in df.columns and len(df) else "<unknown>")
    rep = ValidationReport(machine=name)

    missing = [c for c in META_COLS if c not in df.columns]
    if missing:
        rep.errors.append(f"missing columns: {missing}")
        return rep
    metrics = metric_columns(df)
    if not metrics:
        rep.errors.append("no metric columns")
        return rep
    if len(df) < min_rows:
        rep.errors.append(f"only {len(df)} rows (< {min_rows})")
        return rep

    values = df[metrics].to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        rep.errors.append("infinite values in metrics")
    nan_frac = np.isnan(values).mean(axis=0)
    bad = [metrics[i] for i in np.flatnonzero(nan_frac > max_nan_frac)]
    if bad:
        rep.errors.append(f"metrics above NaN threshold {max_nan_frac:.0%}: {bad[:5]}")
    elif np.isnan(values).any():
        rep.warnings.append(f"{int(np.isnan(values).sum())} NaN values (will be forward-filled)")

    ts = pd.to_datetime(df["timestamp"])
    if not ts.is_monotonic_increasing or ts.duplicated().any():
        rep.errors.append("timestamps are not strictly increasing")
    else:
        gaps = ts.diff().dropna().dt.total_seconds().to_numpy()
        irregular = float(np.mean(gaps != interval_s))
        if irregular > 0.01:
            rep.errors.append(f"{irregular:.1%} of timestamp gaps differ from {interval_s}s")
        elif irregular > 0:
            rep.warnings.append(f"{irregular:.2%} of timestamp gaps differ from {interval_s}s")

    if not set(np.unique(df["label"])).issubset({0, 1}):
        rep.errors.append("label contains values other than 0/1")

    segments = df["segment"].tolist()
    if not set(segments).issubset(set(SEGMENTS)):
        rep.errors.append(f"segment must be one of {SEGMENTS}")
    else:
        seg_num = np.array([SEGMENTS.index(s) for s in segments])
        if (np.diff(seg_num) < 0).any():
            rep.errors.append("normal_ref rows must come before labelled rows")
        if (df.loc[df["segment"] == "normal_ref", "label"] == 1).any():
            rep.warnings.append("normal_ref segment contains incident labels")
        if not (df.loc[df["segment"] == "labelled", "label"] == 1).any():
            rep.warnings.append("no incidents in the labelled segment")

    constant = [m for m in metrics if df[m].nunique(dropna=True) <= 1]
    if constant:
        rep.warnings.append(f"constant metrics: {constant[:5]}")
    return rep
