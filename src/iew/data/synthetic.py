"""Synthetic multi-machine metrics with the same schema as the SMD loader.

Used for tests and offline smoke runs. Incidents are preceded by a ramp on the
first few metrics, so a model that looks at recent trends can learn to warn
before the incident starts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .smd import START, metric_names

_AR_COEF = 0.8
_AR_STD = 1.0 / np.sqrt(1.0 - _AR_COEF**2)  # stationary std of the AR(1) noise


def make_synthetic(
    n_machines: int = 4,
    n_minutes: int = 6000,
    n_metrics: int = 8,
    n_incidents: int = 8,
    precursor_min: int = 12,
    precursor_strength: float = 4.0,
    ref_frac: float = 0.4,
    interval_s: int = 60,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ref_end = int(n_minutes * ref_frac)
    margin, max_len, jitter = 120, 40, 20
    first = ref_end + margin
    last = n_minutes - margin - max_len
    spacing = (last - first) / max(n_incidents, 1)
    if n_incidents and spacing < max_len + 2 * jitter + precursor_min:
        raise ValueError("Too many incidents for n_minutes; increase n_minutes or reduce n_incidents")

    timestamps = START + pd.to_timedelta(np.arange(n_minutes) * interval_s, unit="s")
    segment = ["normal_ref"] * ref_end + ["labelled"] * (n_minutes - ref_end)
    n_signal = min(3, n_metrics)
    n_incident_metrics = min(4, n_metrics)
    unit = precursor_strength * _AR_STD

    frames = []
    for i in range(n_machines):
        group = i % 3 + 1
        name = f"machine-{group}-{i // 3 + 1}"
        t = np.arange(n_minutes)
        values = np.empty((n_minutes, n_metrics), dtype=np.float64)
        for j in range(n_metrics):
            noise = rng.normal(0.0, 1.0, n_minutes)
            ar = np.empty(n_minutes)
            ar[0] = noise[0]
            for k in range(1, n_minutes):
                ar[k] = _AR_COEF * ar[k - 1] + noise[k]
            level, amp = rng.uniform(20, 60), rng.uniform(2, 8)
            values[:, j] = level + amp * np.sin(2 * np.pi * t / 1440 + rng.uniform(0, 2 * np.pi)) + ar

        label = np.zeros(n_minutes, dtype=np.int8)
        for s in np.linspace(first, last, n_incidents).astype(int):
            onset = int(s + rng.integers(-jitter, jitter + 1))
            length = int(rng.integers(15, max_len + 1))
            ramp = np.linspace(0.0, 1.0, precursor_min, endpoint=False) * unit
            values[onset - precursor_min : onset, :n_signal] += ramp[:, None]
            values[onset : onset + length, :n_incident_metrics] += 2.0 * unit
            label[onset : onset + length] = 1

        meta = pd.DataFrame(
            {
                "machine": name,
                "machine_group": group,
                "timestamp": timestamps,
                "segment": segment,
                "label": label,
            }
        )
        frames.append(pd.concat([meta, pd.DataFrame(values.astype(np.float32), columns=metric_names(n_metrics))], axis=1))
    return pd.concat(frames, ignore_index=True)
