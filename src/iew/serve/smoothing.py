"""Alert smoothing: turn a flickering per-tick alert into a stable one.

Rule ("k of n with hold"): a machine is alerting at tick t when at least ``k`` of its last ``n`` raw
alerts fired. Once the condition stops holding, the alert is kept for ``cooldown`` more ticks so it does
not flap off and on. ``k = n = 1, cooldown = 0`` is the identity (no smoothing).

The same class is used online by the API and offline by ``scripts/tune_smoothing.py``, so what is
tuned is exactly what is served.
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class SmoothingConfig:
    k: int = 1
    n: int = 1
    cooldown: int = 0

    def __post_init__(self) -> None:
        if not (1 <= self.k <= self.n):
            raise ValueError(f"need 1 <= k <= n, got k={self.k}, n={self.n}")
        if self.cooldown < 0:
            raise ValueError("cooldown must be >= 0")

    @classmethod
    def from_env(cls) -> "SmoothingConfig":
        return cls(
            k=int(os.environ.get("ALERT_K", 1)),
            n=int(os.environ.get("ALERT_N", 1)),
            cooldown=int(os.environ.get("ALERT_COOLDOWN", 0)),
        )

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class AlertSmoother:
    """Stateful per-machine smoother."""

    def __init__(self, cfg: SmoothingConfig):
        self.cfg = cfg
        self.recent: deque[bool] = deque(maxlen=cfg.n)
        self.hold = 0

    def push(self, raw_alert: bool) -> bool:
        self.recent.append(bool(raw_alert))
        if sum(self.recent) >= self.cfg.k:
            self.hold = self.cfg.cooldown
            return True
        if self.hold > 0:
            self.hold -= 1
            return True
        return False


def smooth_series(raw_alerts: Iterable[bool], cfg: SmoothingConfig) -> list[bool]:
    smoother = AlertSmoother(cfg)
    return [smoother.push(a) for a in raw_alerts]
