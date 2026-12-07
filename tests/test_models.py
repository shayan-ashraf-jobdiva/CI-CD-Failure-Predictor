import numpy as np
import pandas as pd
import pytest

from iew.data import build_dataset, load_split
from iew.models.bundle import IncidentModel
from iew.models.normalize import CLIP, MachineNormalizer
from iew.models.train import REGISTERED_NAME, run_training


def _frames():
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"machine": "a", "m00": rng.normal(100, 10, 500), "m01": np.full(500, 5.0)})
    b = pd.DataFrame({"machine": "b", "m00": rng.normal(1, 0.1, 500), "m01": rng.normal(0, 1, 500)})
    return pd.concat([a, b], ignore_index=True)


def test_normalizer_makes_machines_comparable():
    df = _frames()
    z = MachineNormalizer(["m00", "m01"]).fit(df).transform(df)
    for machine in ("a", "b"):
        col = z[(df["machine"] == machine).to_numpy(), 0]
        assert abs(col.mean()) < 1e-3 and col.std() == pytest.approx(1.0, abs=1e-2)


def test_normalizer_constant_metric_is_finite_and_clipped():
    df = _frames()
    norm = MachineNormalizer(["m00", "m01"]).fit(df)
    shifted = df[df["machine"] == "a"].copy()
    shifted["m01"] = 6.0  # a constant metric suddenly changes
    z = norm.transform(shifted)
    assert np.isfinite(z).all() and z[:, 1].max() == CLIP


def test_normalizer_unknown_machine_uses_pooled_stats():
    df = _frames()
    norm = MachineNormalizer(["m00", "m01"]).fit(df)
    new = pd.DataFrame({"machine": ["zzz"], "m00": [50.0], "m01": [0.0]})
    assert np.isfinite(norm.transform(new)).all()


def test_normalizer_rejects_empty_reference():
    with pytest.raises(ValueError):
        MachineNormalizer(["m00"]).fit(pd.DataFrame({"machine": [], "m00": []}))


@pytest.fixture
def trained(small_cfg, tmp_path):
    dataset = build_dataset(small_cfg, log=lambda *_: None)
    summary = run_training(
        dataset, mlflow_enabled=False, out_dir=tmp_path / "models", log=lambda *_: None
    )
    return dataset, summary


def test_models_learn_planted_signal_and_beat_baseline(trained):
    _, summary = trained
    res = summary["results"]
    assert set(res) == {"zscore_baseline", "isolation_forest", "logistic", "lightgbm"}
    assert res["lightgbm"]["test"]["pr_auc"] > 0.3
    assert res["lightgbm"]["test"]["pr_auc"] > 3 * res["zscore_baseline"]["test"]["pr_auc"]


def test_threshold_is_chosen_on_validation_only(trained):
    _, summary = trained
    for res in summary["results"].values():
        assert res["val"]["threshold"] == res["test"]["threshold"]


def test_champion_is_best_on_validation(trained):
    _, summary = trained
    best = max(summary["results"], key=lambda k: summary["results"][k]["val"]["pr_auc"])
    assert summary["champion"] == best


def test_bundle_roundtrip_reproduces_scores(trained):
    dataset, summary = trained
    bundle = IncidentModel.load(summary["bundle_path"])
    test = load_split(dataset, "test")
    scores = bundle.score(test)
    pred = bundle.predict(test)
    assert scores.shape == (len(test),)
    assert (pred["alert"].to_numpy() == (scores >= bundle.threshold)).all()
    assert bundle.dataset_id == summary["dataset_id"]
    np.testing.assert_allclose(scores, IncidentModel.load(summary["bundle_path"]).score(test))


def test_bundle_rejects_missing_feature_columns(trained):
    dataset, summary = trained
    bundle = IncidentModel.load(summary["bundle_path"])
    test = load_split(dataset, "test").drop(columns=[bundle.feature_columns[0]])
    with pytest.raises(ValueError, match="Missing"):
        bundle.score(test)


def test_mlflow_logging_and_registry(small_cfg, tmp_path):
    import mlflow
    from mlflow import MlflowClient

    dataset = build_dataset(small_cfg, log=lambda *_: None)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    summary = run_training(
        dataset, only=["zscore_baseline", "logistic"], tracking_uri=uri,
        out_dir=tmp_path / "models", log=lambda *_: None,
    )
    assert summary["registered_version"] == 1
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name("incident-early-warning")
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 3  # parent + one child per model
    parent = [r for r in runs if "champion" in r.data.tags][0]
    assert parent.data.tags["dataset_id"] == summary["dataset_id"]
    assert "champion_test_pr_auc" in parent.data.metrics
    mv = client.get_model_version_by_alias(REGISTERED_NAME, "candidate")
    assert mv.tags["dataset_id"] == summary["dataset_id"]


def test_empty_positive_train_split_is_rejected(small_cfg, tmp_path):
    dataset = build_dataset(small_cfg, log=lambda *_: None)
    import shutil
    from pathlib import Path

    clone = tmp_path / "clone"
    shutil.copytree(dataset, clone)
    for f in (clone / "train").glob("*.parquet"):
        df = pd.read_parquet(f)
        df["y"] = 0
        df.to_parquet(f, index=False)
    with pytest.raises(ValueError, match="No positive rows"):
        run_training(clone, mlflow_enabled=False, out_dir=tmp_path / "m", log=lambda *_: None)
