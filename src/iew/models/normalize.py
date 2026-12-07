"""Per-machine standardisation fitted on the incident-free ``reference`` split.

Machines differ wildly in scale (SMD metrics are anonymous and machine-specific), so pooling raw
values across machines would mostly teach a model *which machine* it is looking at. Instead each
feature is z-scored against that machine's own normal behaviour. In production this corresponds
to a warm-up period for a new machine before predictions are trusted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLIP = 10.0
MIN_STD = 1e-6


class MachineNormalizer:
    def __init__(self, feature_columns: list[str]):
        self.feature_columns = list(feature_columns)
        self.stats_: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.pooled_: tuple[np.ndarray, np.ndarray] | None = None

    def fit(self, reference: pd.DataFrame) -> "MachineNormalizer":
        if reference.empty:
            raise ValueError("Cannot fit normaliser: reference split is empty")
        for machine, g in reference.groupby("machine"):
            self.stats_[str(machine)] = self._stats(g[self.feature_columns].to_numpy(np.float64))
        self.pooled_ = self._stats(reference[self.feature_columns].to_numpy(np.float64))
        return self

    @staticmethod
    def _stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = x.mean(axis=0)
        std = np.maximum(x.std(axis=0), MIN_STD)
        return mean, std

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Return a float32 array of z-scores (clipped to +-10), row-aligned with ``df``."""
        if self.pooled_ is None:
            raise RuntimeError("Normaliser is not fitted")
        x = df[self.feature_columns].to_numpy(np.float64)
        out = np.empty_like(x)
        machines = df["machine"].astype(str).to_numpy()
        for machine in np.unique(machines):
            mean, std = self.stats_.get(machine, self.pooled_)
            idx = machines == machine
            out[idx] = (x[idx] - mean) / std
        return np.clip(out, -CLIP, CLIP).astype(np.float32)

    def known_machines(self) -> list[str]:
        return sorted(self.stats_)
