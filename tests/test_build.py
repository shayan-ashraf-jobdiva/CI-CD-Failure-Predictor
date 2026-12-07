import numpy as np
import pandas as pd
import pytest

from iew.config import Config
from iew.data import build_dataset, load_manifest, load_split
from iew.data.build import process_machine
from iew.data.synthetic import make_synthetic

NON_FEATURES = {"y", "label_point", "steps_to_onset", "in_incident", "machine", "machine_group", "timestamp"}


@pytest.fixture
def dataset(small_cfg):
    return build_dataset(small_cfg, log=lambda *_: None)


def test_manifest_contents(dataset, small_cfg):
    m = load_manifest(dataset)
    assert m["dataset_id"] == dataset.name
    assert m["target"] == "y" and m["horizon_min"] == 10
    assert len(m["feature_columns"]) == 6 * (1 + 4 * 3)
    for split in ("train", "val", "test"):
        assert m["splits"][split]["positives"] > 0
    assert m["config"]["labels"]["horizon_min"] == 10


def test_no_target_or_label_columns_in_feature_list(dataset):
    m = load_manifest(dataset)
    assert not NON_FEATURES & set(m["feature_columns"])


def test_features_are_finite(dataset):
    m = load_manifest(dataset)
    for split in ("reference", "train", "val", "test"):
        df = load_split(dataset, split)
        x = df[m["feature_columns"]].to_numpy()
        assert np.isfinite(x).all(), split


def test_splits_are_time_ordered_with_gap_per_machine(dataset):
    horizon = pd.Timedelta(minutes=10)
    parts = {s: load_split(dataset, s) for s in ("reference", "train", "val", "test")}
    for machine in parts["train"]["machine"].unique():
        span = {
            s: (g["timestamp"].min(), g["timestamp"].max())
            for s, df in parts.items()
            for g in [df[df["machine"] == machine]]
            if len(g)
        }
        assert span["reference"][1] + horizon <= span["train"][0]
        assert span["train"][1] + horizon < span["val"][0]
        assert span["val"][1] + horizon < span["test"][0]


def test_in_incident_rows_excluded(dataset):
    for split in ("train", "val", "test"):
        assert not load_split(dataset, split)["in_incident"].any()


def test_reference_has_only_negatives(dataset):
    ref = load_split(dataset, "reference")
    assert len(ref) > 0 and ref["y"].sum() == 0 and ref["label_point"].sum() == 0


def test_positives_are_followed_by_an_incident_onset(dataset):
    """Independent check of the label: re-derive y from the raw timeline."""
    cfg_syn = make_synthetic(n_machines=3, n_minutes=3000, n_metrics=6, n_incidents=6, seed=1)
    train = load_split(dataset, "train")
    machine = train["machine"].iloc[0]
    raw = cfg_syn[cfg_syn["machine"] == machine].set_index("timestamp")
    pos = train[(train["machine"] == machine) & (train["y"] == 1)]
    assert len(pos) > 0
    for ts in pos["timestamp"].iloc[:50]:
        future = raw.loc[ts + pd.Timedelta(minutes=1) : ts + pd.Timedelta(minutes=10), "label"]
        assert future.max() == 1  # an incident point exists within the horizon
        assert raw.loc[ts, "label"] == 0  # and we are not already in one


def test_precursor_signal_is_present(dataset):
    train = load_split(dataset, "train")
    assert train.loc[train["y"] == 1, "m00__mean_5"].mean() > train.loc[train["y"] == 0, "m00__mean_5"].mean()


def test_rebuild_is_idempotent(small_cfg):
    first = build_dataset(small_cfg, log=lambda *_: None)
    second = build_dataset(small_cfg, log=lambda *_: None)
    assert first == second


def test_config_change_creates_new_version(small_cfg):
    a = build_dataset(small_cfg, log=lambda *_: None)
    d = small_cfg.to_dict()
    d["labels"]["horizon_min"] = 15
    b = build_dataset(Config.from_dict(d), log=lambda *_: None)
    assert a != b


def test_invalid_raw_data_aborts_build(small_cfg, monkeypatch):
    import iew.data.build as build_mod

    def broken(cfg):
        df = make_synthetic(n_machines=1, n_minutes=1500, n_metrics=4, n_incidents=3)
        df["m00"] = np.nan
        yield df

    monkeypatch.setattr(build_mod, "iter_raw", broken)
    with pytest.raises(build_mod.DataValidationError):
        build_dataset(small_cfg, log=lambda *_: None)
    assert not (small_cfg.data.processed_dir and (pd.io.common.Path(small_cfg.data.processed_dir) / "_building").exists())


def test_stride_thins_rows(small_cfg):
    raw = make_synthetic(n_machines=1, n_minutes=3000, n_metrics=6, n_incidents=6, seed=1)
    d = small_cfg.to_dict()
    d["data"]["stride"] = 5
    thin = process_machine(raw, Config.from_dict(d))[0]["train"]
    full = process_machine(raw, small_cfg)[0]["train"]
    assert 4 * len(thin) <= len(full) <= 6 * len(thin)
