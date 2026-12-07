"""Loader and downloader for the Server Machine Dataset (SMD).

SMD (Su et al., KDD 2019, from the OmniAnomaly repository) has 28 machines in
three groups, 38 metrics per machine, sampled once per minute. For every machine
the first half (``train``) is anomaly-free and the second half (``test``) comes
with point labels (``test_label``).

Caveats that matter for modelling:
  * The files have no header and no timestamps. Metrics are named m00..m37 and
    timestamps are synthesised from a fixed start at the sampling interval.
  * Only the second half contains incidents. We therefore keep the first half as
    ``segment == "normal_ref"`` and split the labelled half chronologically.
"""
from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
N_METRICS = 38
SMD_MACHINES = tuple(
    f"machine-{g}-{i}" for g, n in ((1, 8), (2, 9), (3, 11)) for i in range(1, n + 1)
)
START = pd.Timestamp("2020-01-01")
_SUBDIRS = ("train", "test", "test_label")


def metric_names(n: int = N_METRICS) -> list[str]:
    return [f"m{j:02d}" for j in range(n)]


def machine_group(name: str) -> int:
    match = re.fullmatch(r"machine-(\d+)-\d+", name)
    if not match:
        raise ValueError(f"Unexpected machine name: {name!r}")
    return int(match.group(1))


def _machine_key(name: str) -> tuple[int, ...]:
    return tuple(int(x) for x in name.split("-")[1:])


def list_machines(raw_dir: str | Path) -> list[str]:
    root = Path(raw_dir)
    if not (root / "train").is_dir():
        return []
    names = [
        p.stem
        for p in (root / "train").glob("machine-*.txt")
        if (root / "test" / p.name).exists() and (root / "test_label" / p.name).exists()
    ]
    return sorted(names, key=_machine_key)


def load_machine(raw_dir: str | Path, machine: str, interval_s: int = 60) -> pd.DataFrame:
    root = Path(raw_dir)
    train = pd.read_csv(root / "train" / f"{machine}.txt", header=None, dtype=np.float32)
    test = pd.read_csv(root / "test" / f"{machine}.txt", header=None, dtype=np.float32)
    labels = pd.read_csv(root / "test_label" / f"{machine}.txt", header=None)[0].to_numpy()

    if train.shape[1] != test.shape[1]:
        raise ValueError(f"{machine}: train has {train.shape[1]} columns, test has {test.shape[1]}")
    if len(labels) != len(test):
        raise ValueError(f"{machine}: {len(labels)} labels for {len(test)} test rows")

    values = np.vstack([train.to_numpy(), test.to_numpy()])
    n = len(values)
    meta = pd.DataFrame(
        {
            "machine": machine,
            "machine_group": machine_group(machine),
            "timestamp": START + pd.to_timedelta(np.arange(n) * interval_s, unit="s"),
            "segment": ["normal_ref"] * len(train) + ["labelled"] * len(test),
            "label": np.concatenate([np.zeros(len(train), dtype=np.int8), labels.astype(np.int8)]),
        }
    )
    metrics = pd.DataFrame(values, columns=metric_names(values.shape[1]))
    return pd.concat([meta, metrics], axis=1)


def _fetch(url: str, dest: Path, timeout: int = 60) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "iew-downloader"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    head = data[:200].decode("utf-8", "ignore").strip()
    if not head or head.startswith("<"):
        raise ValueError(f"Unexpected (non-data) response from {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    part.write_bytes(data)
    part.replace(dest)


def download_smd(
    raw_dir: str | Path,
    machines: Iterable[str] | None = None,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Download train/test/test_label files for the given machines (default: all 28)."""
    machines = list(machines) if machines else list(SMD_MACHINES)
    unknown = sorted(set(machines) - set(SMD_MACHINES))
    if unknown:
        raise ValueError(f"Unknown SMD machines: {unknown}")
    root = Path(raw_dir)
    for machine in machines:
        for sub in _SUBDIRS:
            dest = root / sub / f"{machine}.txt"
            if dest.exists() and dest.stat().st_size > 0:
                continue
            log(f"downloading {sub}/{machine}.txt")
            _fetch(f"{BASE_URL}/{sub}/{machine}.txt", dest)
    return machines
