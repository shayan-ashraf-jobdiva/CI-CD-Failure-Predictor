"""Typed configuration loaded from YAML."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SyntheticConfig:
    n_machines: int = 4
    n_minutes: int = 6000
    n_metrics: int = 8
    n_incidents: int = 8
    precursor_min: int = 12
    precursor_strength: float = 4.0
    seed: int = 0


@dataclass(frozen=True)
class DataConfig:
    source: str = "smd"
    raw_dir: str = "data/raw/smd"
    processed_dir: str = "data/processed"
    machines: tuple[str, ...] | None = None
    sample_interval_s: int = 60
    max_nan_frac: float = 0.05
    stride: int = 1
    sim_close_gap: int = 3  # sim source: merge SLO flaps shorter than this many ticks
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)

    def __post_init__(self) -> None:
        if self.source not in {"smd", "synthetic", "sim"}:
            raise ValueError(f"data.source must be 'smd', 'synthetic' or 'sim', got {self.source!r}")
        if self.stride < 1:
            raise ValueError("data.stride must be >= 1")
        if self.machines is not None:
            object.__setattr__(self, "machines", tuple(self.machines))


@dataclass(frozen=True)
class LabelConfig:
    horizon_min: int = 10
    min_incident_len: int = 1
    exclude_in_incident: bool = True

    def __post_init__(self) -> None:
        if self.horizon_min < 1:
            raise ValueError("labels.horizon_min must be >= 1")
        if self.min_incident_len < 1:
            raise ValueError("labels.min_incident_len must be >= 1")


@dataclass(frozen=True)
class FeatureConfig:
    windows: tuple[int, ...] = (5, 15, 60)

    def __post_init__(self) -> None:
        windows = tuple(int(w) for w in self.windows)
        if not windows or any(w < 2 for w in windows):
            raise ValueError("features.windows must be a non-empty list of ints >= 2")
        object.__setattr__(self, "windows", windows)


@dataclass(frozen=True)
class SplitConfig:
    train_frac: float = 0.6
    val_frac: float = 0.2

    def __post_init__(self) -> None:
        if not (0 < self.train_frac and 0 < self.val_frac and self.train_frac + self.val_frac < 1):
            raise ValueError("split fractions must be > 0 and train_frac + val_frac < 1")


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    split: SplitConfig = field(default_factory=SplitConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "Config":
        raw = dict(raw or {})
        unknown = set(raw) - {"data", "labels", "features", "split"}
        if unknown:
            raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")
        data_raw = dict(raw.get("data") or {})
        synthetic = _build(SyntheticConfig, data_raw.pop("synthetic", None))
        return cls(
            data=_build(DataConfig, data_raw, synthetic=synthetic),
            labels=_build(LabelConfig, raw.get("labels")),
            features=_build(FeatureConfig, raw.get("features")),
            split=_build(SplitConfig, raw.get("split")),
        )

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self), default=list))

    def fingerprint(self) -> str:
        """Hash of everything that affects dataset content (not file locations)."""
        d = self.to_dict()
        d["data"].pop("raw_dir", None)
        d["data"].pop("processed_dir", None)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def _build(cls: type, raw: dict[str, Any] | None, **extra: Any) -> Any:
    raw = dict(raw or {})
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw, **extra)


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as fh:
        return Config.from_dict(yaml.safe_load(fh))
