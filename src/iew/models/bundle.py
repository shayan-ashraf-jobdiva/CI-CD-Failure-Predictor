"""Deployable model bundle: normaliser + scorer + alert threshold + provenance.

This single object is what gets logged to MLflow and loaded by the API in the next stage, so the
service applies exactly the preprocessing and threshold used at evaluation time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .normalize import MachineNormalizer


@dataclass
class IncidentModel:
    name: str
    normalizer: MachineNormalizer
    scorer: Any
    threshold: float
    horizon_min: int
    dataset_id: str
    metadata: dict = field(default_factory=dict)

    @property
    def feature_columns(self) -> list[str]:
        return self.normalizer.feature_columns

    def score(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Missing {len(missing)} feature columns, e.g. {missing[:3]}")
        return self.scorer.score(self.normalizer.transform(df))

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        s = self.score(df)
        return pd.DataFrame({"risk_score": s, "alert": s >= self.threshold}, index=df.index)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "IncidentModel":
        model = joblib.load(path)
        if not isinstance(model, IncidentModel):
            raise TypeError(f"{path} does not contain an IncidentModel")
        return model
