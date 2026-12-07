import numpy as np
import pytest

from iew.config import Config
from iew.data import build_dataset, load_manifest
from iew.data.smd import SMD_MACHINES, list_machines, load_machine, machine_group


def _write_fake_smd(root, machines=("machine-1-1", "machine-2-3"), n_train=800, n_test=1200, n_metrics=38):
    rng = np.random.default_rng(0)
    for sub in ("train", "test", "test_label"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    for name in machines:
        train = rng.normal(size=(n_train, n_metrics))
        test = rng.normal(size=(n_test, n_metrics))
        label = np.zeros(n_test, dtype=int)
        for onset in (200, 500, 800, 1050):
            test[onset - 10 : onset, :3] += np.linspace(0, 4, 10)[:, None]
            test[onset : onset + 20, :5] += 8
            label[onset : onset + 20] = 1
        np.savetxt(root / "train" / f"{name}.txt", train, delimiter=",", fmt="%.5f")
        np.savetxt(root / "test" / f"{name}.txt", test, delimiter=",", fmt="%.5f")
        np.savetxt(root / "test_label" / f"{name}.txt", label, fmt="%d")


def test_machine_catalogue():
    assert len(SMD_MACHINES) == 28
    assert machine_group("machine-3-11") == 3
    with pytest.raises(ValueError):
        machine_group("server-1")


def test_load_machine_shape_and_segments(tmp_path):
    _write_fake_smd(tmp_path)
    df = load_machine(tmp_path, "machine-1-1")
    assert len(df) == 2000
    assert (df["segment"].iloc[:800] == "normal_ref").all()
    assert (df["segment"].iloc[800:] == "labelled").all()
    assert df["label"].iloc[:800].sum() == 0 and df["label"].sum() == 80
    assert df["timestamp"].is_monotonic_increasing
    assert df.filter(regex=r"^m\d\d$").shape[1] == 38


def test_list_machines_sorts_numerically_and_requires_all_files(tmp_path):
    _write_fake_smd(tmp_path, machines=("machine-1-10", "machine-1-2"))
    (tmp_path / "test_label" / "machine-1-10.txt").unlink()
    assert list_machines(tmp_path) == ["machine-1-2"]


def test_label_length_mismatch_raises(tmp_path):
    _write_fake_smd(tmp_path, machines=("machine-1-1",))
    np.savetxt(tmp_path / "test_label" / "machine-1-1.txt", np.zeros(5, dtype=int), fmt="%d")
    with pytest.raises(ValueError):
        load_machine(tmp_path, "machine-1-1")


def test_full_build_from_smd_files(tmp_path):
    raw = tmp_path / "raw"
    _write_fake_smd(raw)
    cfg = Config.from_dict(
        {
            "data": {"source": "smd", "raw_dir": str(raw), "processed_dir": str(tmp_path / "out"), "stride": 2},
            "labels": {"horizon_min": 10},
            "features": {"windows": [5, 15]},
        }
    )
    out = build_dataset(cfg, log=lambda *_: None)
    m = load_manifest(out)
    assert set(m["machines"]) == {"machine-1-1", "machine-2-3"}
    assert len(m["feature_columns"]) == 38 * 9
    assert all(m["splits"][s]["positives"] > 0 for s in ("train", "val", "test"))


def test_missing_raw_data_gives_helpful_error(tmp_path):
    cfg = Config.from_dict({"data": {"source": "smd", "raw_dir": str(tmp_path / "nope"), "processed_dir": str(tmp_path / "o")}})
    with pytest.raises(FileNotFoundError, match="download_smd"):
        build_dataset(cfg, log=lambda *_: None)
