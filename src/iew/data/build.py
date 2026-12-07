"""End-to-end data pipeline:  source -> validate -> label -> features -> split -> versioned parquet.

Run:  python -m iew.data.build --config configs/default.yaml

Output (``<processed_dir>/<dataset_id>/``):
    manifest.json            config, data fingerprint, row/positive counts, feature list
    <split>/<machine>.parquet   one file per machine for each of reference/train/val/test

``dataset_id`` hashes the config together with the raw data content, so any
change to data or settings produces a new, comparable dataset version.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import pandas as pd

from ..config import Config, load_config
from .features import build_features
from .labels import make_horizon_labels
from .schema import metric_columns
from .smd import list_machines, load_machine
from .split import SPLITS, assign_splits
from .synthetic import make_synthetic
from .validate import DataValidationError, validate_raw


def iter_raw(cfg: Config) -> Iterator[pd.DataFrame]:
    """Yield one raw frame per machine."""
    if cfg.data.source == "sim":
        from . import sim

        machines = list(cfg.data.machines) if cfg.data.machines else sim.list_machines(cfg.data.raw_dir)
        if not machines:
            raise FileNotFoundError(
                f"No recorded fleet data in {cfg.data.raw_dir!r}. Record it with: python -m iew.sim.fleet --out {cfg.data.raw_dir}"
            )
        for machine in machines:
            yield sim.load_machine(cfg.data.raw_dir, machine, cfg.data.sample_interval_s, cfg.data.sim_close_gap)
    elif cfg.data.source == "smd":
        machines = list(cfg.data.machines) if cfg.data.machines else list_machines(cfg.data.raw_dir)
        if not machines:
            raise FileNotFoundError(
                f"No SMD machines found in {cfg.data.raw_dir!r}. "
                "Run: python scripts/download_smd.py   (or use configs/synthetic.yaml)"
            )
        for machine in machines:
            yield load_machine(cfg.data.raw_dir, machine, cfg.data.sample_interval_s)
    else:
        syn = cfg.data.synthetic
        frame = make_synthetic(
            n_machines=syn.n_machines,
            n_minutes=syn.n_minutes,
            n_metrics=syn.n_metrics,
            n_incidents=syn.n_incidents,
            precursor_min=syn.precursor_min,
            precursor_strength=syn.precursor_strength,
            interval_s=cfg.data.sample_interval_s,
            seed=syn.seed,
        )
        for _, group in frame.groupby("machine", sort=False):
            yield group.reset_index(drop=True)


def process_machine(raw: pd.DataFrame, cfg: Config) -> tuple[dict[str, pd.DataFrame], list[str], dict]:
    """Label, featurise and split one machine. Returns (frames by split, feature names, row accounting)."""
    raw = raw.reset_index(drop=True)
    metrics = metric_columns(raw)
    raw[metrics] = raw[metrics].ffill()  # causal fill only

    horizon = cfg.labels.horizon_min
    labels = make_horizon_labels(raw["label"].to_numpy(), horizon, cfg.labels.min_incident_len)
    feats = build_features(raw, cfg.features.windows)

    n = len(raw)
    is_labelled = (raw["segment"] == "labelled").to_numpy()
    labelled_start = int(np.argmax(is_labelled)) if is_labelled.any() else n
    split_of = assign_splits(n, labelled_start, horizon, cfg.split.train_frac, cfg.split.val_frac)

    valid = feats.notna().all(axis=1).to_numpy()
    on_stride = (np.arange(n) % cfg.data.stride) == 0
    keep = valid & on_stride
    in_incident = labels["in_incident"].to_numpy()
    if cfg.labels.exclude_in_incident:
        keep &= ~in_incident

    table = pd.concat(
        [
            raw[["machine", "machine_group", "timestamp"]],
            raw[["label"]].rename(columns={"label": "label_point"}),
            labels,
            feats,
        ],
        axis=1,
    )
    frames = {s: table.loc[keep & (split_of == s)].reset_index(drop=True) for s in SPLITS}
    accounting = {
        "rows": n,
        "warmup_dropped": int((~valid).sum()),
        "purged": int((split_of == "purged").sum()),
        "in_incident_excluded": int(in_incident.sum()) if cfg.labels.exclude_in_incident else 0,
    }
    return frames, list(feats.columns), accounting


def build_dataset(cfg: Config, force: bool = False, log: Callable[[str], None] = print) -> Path:
    base = Path(cfg.data.processed_dir)
    tmp = base / "_building"
    if tmp.exists():
        shutil.rmtree(tmp)
    for split in SPLITS:
        (tmp / split).mkdir(parents=True)

    fingerprint = hashlib.sha256()
    per_split: dict[str, dict[str, dict[str, int]]] = {s: {} for s in SPLITS}
    machines: dict[str, dict] = {}
    warnings: list[str] = []
    feature_cols: list[str] | None = None

    for raw in iter_raw(cfg):
        machine = str(raw["machine"].iloc[0])
        report = validate_raw(
            raw,
            machine=machine,
            max_nan_frac=cfg.data.max_nan_frac,
            interval_s=cfg.data.sample_interval_s,
        )
        warnings += [f"{machine}: {w}" for w in report.warnings]
        if not report.ok:
            shutil.rmtree(tmp, ignore_errors=True)
            raise DataValidationError("; ".join(report.errors) + f" [{machine}]")

        fingerprint.update(machine.encode())
        fingerprint.update(pd.util.hash_pandas_object(raw, index=False).to_numpy().tobytes())

        frames, cols, accounting = process_machine(raw, cfg)
        feature_cols = feature_cols or cols
        machines[machine] = accounting
        for split, frame in frames.items():
            per_split[split][machine] = {"rows": len(frame), "positives": int(frame["y"].sum())}
            if len(frame):
                frame.to_parquet(tmp / split / f"{machine}.parquet", index=False)
        log(f"  {machine}: " + ", ".join(f"{s}={len(f)}" for s, f in frames.items()))

    split_summary = {}
    for split, by_machine in per_split.items():
        rows = sum(v["rows"] for v in by_machine.values())
        pos = sum(v["positives"] for v in by_machine.values())
        split_summary[split] = {
            "rows": rows,
            "positives": pos,
            "positive_rate": round(pos / rows, 6) if rows else None,
            "machines_without_positives": sorted(m for m, v in by_machine.items() if v["positives"] == 0),
            "per_machine": by_machine,
        }
    for split in ("train", "val", "test"):
        if split_summary[split]["positives"] == 0:
            warnings.append(f"split '{split}' has no positive rows; metrics on it will be undefined")

    dataset_id = hashlib.sha256((cfg.fingerprint() + fingerprint.hexdigest()).encode()).hexdigest()[:12]
    manifest = {
        "dataset_id": dataset_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        "config_fingerprint": cfg.fingerprint(),
        "raw_data_fingerprint": fingerprint.hexdigest(),
        "target": "y",
        "horizon_min": cfg.labels.horizon_min,
        "feature_columns": feature_cols or [],
        "splits": split_summary,
        "machines": machines,
        "warnings": warnings,
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2))

    final = base / dataset_id
    if final.exists():
        if not force:
            shutil.rmtree(tmp)
            log(f"dataset {dataset_id} already exists (use --force to rebuild)")
            return final
        shutil.rmtree(final)
    tmp.rename(final)
    return final


def load_manifest(dataset_dir: str | Path) -> dict:
    return json.loads((Path(dataset_dir) / "manifest.json").read_text())


def load_split(dataset_dir: str | Path, split: str) -> pd.DataFrame:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    files = sorted((Path(dataset_dir) / split).glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the versioned incident-prediction dataset.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="store_true", help="rebuild even if this dataset version exists")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"Building dataset (source={cfg.data.source}, horizon={cfg.labels.horizon_min} min)")
    out = build_dataset(cfg, force=args.force)
    manifest = load_manifest(out)
    print(f"\nDataset {manifest['dataset_id']} -> {out}")
    print(f"{len(manifest['feature_columns'])} features")
    for split in SPLITS:
        s = manifest["splits"][split]
        rate = f"{s['positive_rate']:.2%}" if s["positive_rate"] is not None else "n/a"
        print(f"  {split:<9} rows={s['rows']:>8}  positives={s['positives']:>6}  rate={rate}")
    shown = manifest["warnings"][:5]
    for w in shown:
        print(f"  warning: {w}")
    if len(manifest["warnings"]) > len(shown):
        print(f"  ... {len(manifest['warnings']) - len(shown)} more warnings (see manifest.json)")


if __name__ == "__main__":
    main()
