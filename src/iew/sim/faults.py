"""Fault model: what is injected, how it ramps, and the randomised schedule.

Gradual faults ramp their intensity linearly from 0 to 1 over ``ramp_s`` seconds, hold at 1 for
``hold_s`` seconds, then clear. They mimic degradations that leave early traces in resource and
saturation metrics. The abrupt outage has no ramp: it is deliberately *unpredictable* and is
kept in the mix so reported recall is not inflated by only including easy incident types.

    memory_leak     process memory grows; near the limit the service thrashes (modelled latency penalty)
    cpu_saturation  a busy thread steals CPU time from the event loop (a real GIL/CPU effect)
    latency_creep   a downstream API gets slower
    db_contention   queries hold pool connections longer until the pool saturates and requests queue
    error_burst     the share of failing requests rises
    abrupt_outage   a dependency fails hard and instantly
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

GRADUAL_KINDS = ("memory_leak", "cpu_saturation", "latency_creep", "db_contention", "error_burst")
ABRUPT_KIND = "abrupt_outage"
ALL_KINDS = GRADUAL_KINDS + (ABRUPT_KIND,)


@dataclass(frozen=True)
class FaultSpec:
    kind: str
    start_s: float  # seconds from the start of the run (0 for a fault applied "now" via the admin API)
    ramp_s: float
    hold_s: float

    def __post_init__(self) -> None:
        if self.kind not in ALL_KINDS:
            raise ValueError(f"unknown fault kind {self.kind!r}; expected one of {ALL_KINDS}")
        if self.ramp_s < 0 or self.hold_s <= 0:
            raise ValueError("ramp_s must be >= 0 and hold_s > 0")
        if self.kind == ABRUPT_KIND and self.ramp_s != 0:
            raise ValueError("abrupt_outage must have ramp_s == 0")

    @property
    def end_s(self) -> float:
        return self.start_s + self.ramp_s + self.hold_s

    def intensity(self, t: float) -> float:
        """Fault intensity in [0, 1] at time ``t`` (same clock as ``start_s``)."""
        dt = t - self.start_s
        if dt < 0 or dt >= self.ramp_s + self.hold_s:
            return 0.0
        if dt < self.ramp_s:
            return dt / self.ramp_s
        return 1.0

    def to_dict(self) -> dict:
        return asdict(self) | {"end_s": self.end_s}


def make_schedule(
    seed: int,
    duration_s: float,
    ref_s: float,
    *,
    abrupt_frac: float = 0.2,
    ramp_range: tuple[float, float] = (25.0, 45.0),
    hold_range: tuple[float, float] = (15.0, 25.0),
    gap_range: tuple[float, float] = (30.0, 45.0),
) -> list[FaultSpec]:
    """Random, non-overlapping fault schedule after a fault-free reference period of ``ref_s``."""
    rng = random.Random(seed)
    specs: list[FaultSpec] = []
    t = ref_s + rng.uniform(*gap_range)
    worst = ramp_range[1] + hold_range[1]
    while t + worst < duration_s:
        if rng.random() < abrupt_frac:
            spec = FaultSpec(ABRUPT_KIND, t, 0.0, rng.uniform(*hold_range))
        else:
            spec = FaultSpec(rng.choice(GRADUAL_KINDS), t, rng.uniform(*ramp_range), rng.uniform(*hold_range))
        specs.append(spec)
        t = spec.end_s + rng.uniform(*gap_range)
    return specs
