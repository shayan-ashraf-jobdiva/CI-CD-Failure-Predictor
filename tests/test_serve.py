import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from iew.data import build_dataset, load_split
from iew.data.features import build_features
from iew.data.synthetic import make_synthetic
from iew.models.bundle import IncidentModel
from iew.models.train import run_training
from iew.serve.app import create_app
from iew.serve.loading import load_from_registry, load_model_from_env

SYN = dict(n_machines=3, n_minutes=3000, n_metrics=6, n_incidents=6, seed=1)  # same data as conftest.small_cfg


@pytest.fixture
def trained(small_cfg, tmp_path):
    dataset = build_dataset(small_cfg, log=lambda *_: None)
    summary = run_training(dataset, mlflow_enabled=False, out_dir=tmp_path / "models", log=lambda *_: None)
    return dataset, summary, IncidentModel.load(summary["bundle_path"])


@pytest.fixture
def client(trained, tmp_path):
    _, _, model = trained
    with TestClient(create_app(model, source="test", log_path=str(tmp_path / "preds.jsonl"))) as c:
        c.log_path = tmp_path / "preds.jsonl"
        yield c


@pytest.fixture
def raw_machine():
    df = make_synthetic(**SYN)
    name = df["machine"].iloc[0]
    return df[df["machine"] == name].reset_index(drop=True)


def _tick(row, raw):
    return {k: float(row[k]) for k in raw}


def test_health_and_model_contract(client, trained):
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/model").json()
    assert info["raw_metrics"] == [f"m{j:02d}" for j in range(6)]
    assert info["windows"] == [5, 15, 30] and info["warmup_ticks"] == 31
    assert info["dataset_id"] == trained[1]["dataset_id"]


def test_warmup_then_scored(client, raw_machine):
    raw = client.get("/model").json()["raw_metrics"]
    statuses = [client.post("/ingest", json={"machine": "a", "metrics": _tick(r, raw)}).json()["status"]
                for _, r in raw_machine.head(40).iterrows()]
    assert statuses[:30] == ["warming_up"] * 30
    assert statuses[30:] == ["ok"] * 10


def test_online_scores_match_offline_scores(client, trained, raw_machine):
    """Training/serving skew guard: streaming ticks must reproduce offline feature + score exactly."""
    _, _, model = trained
    raw = client.get("/model").json()["raw_metrics"]
    n = 400
    online = []
    for _, r in raw_machine.head(n).iterrows():
        out = client.post("/ingest", json={"machine": raw_machine["machine"].iloc[0], "metrics": _tick(r, raw)}).json()
        online.append(out["risk_score"])
    feats = build_features(raw_machine.head(n), [5, 15, 30])
    feats.insert(0, "machine", raw_machine["machine"].iloc[0])
    offline = model.score(feats.iloc[30:])
    np.testing.assert_allclose(np.array(online[30:]), offline, atol=1e-4)


def test_machines_have_independent_buffers(client, raw_machine):
    raw = client.get("/model").json()["raw_metrics"]
    for i, (_, r) in enumerate(raw_machine.head(35).iterrows()):
        client.post("/ingest", json={"machine": "a", "metrics": _tick(r, raw)})
        if i < 5:
            b = client.post("/ingest", json={"machine": "b", "metrics": _tick(r, raw)}).json()
    assert b["status"] == "warming_up" and b["ticks_buffered"] == 5


def test_invalid_input_rejected(client):
    assert client.post("/ingest", json={"machine": "a", "metrics": {"m00": 1.0}}).status_code == 422
    assert client.post("/ingest", json={"metrics": {}}).status_code == 422
    body = '{"machine":"a","metrics":{%s}}'
    ok = ",".join(f'"m0{j}":1.0' for j in range(1, 6))
    for bad in ("NaN", "Infinity"):
        r = client.post("/ingest", content=body % (f'"m00":{bad},' + ok), headers={"content-type": "application/json"})
        assert r.status_code == 422, bad


def test_predict_batch_matches_offline(client, trained):
    dataset, _, model = trained
    test = load_split(dataset, "test").head(50)
    rows = test[["machine"] + model.feature_columns].to_dict("records")
    preds = client.post("/predict/batch", json={"rows": rows}).json()["predictions"]
    np.testing.assert_allclose([p["risk_score"] for p in preds], model.score(test), atol=1e-6)
    assert [p["alert"] for p in preds] == (model.score(test) >= model.threshold).tolist()


def test_predict_batch_validation(client, trained):
    assert client.post("/predict/batch", json={"rows": []}).status_code == 422
    assert client.post("/predict/batch", json={"rows": [{"machine": "a", "m00": 1}]}).status_code == 422
    assert client.post("/predict/batch", json={"rows": [{}] * 1001}).status_code == 422


def test_prediction_log_written(client, raw_machine):
    raw = client.get("/model").json()["raw_metrics"]
    for _, r in raw_machine.head(40).iterrows():
        client.post("/ingest", json={"machine": "a", "timestamp": 1.5, "metrics": _tick(r, raw)})
    lines = [json.loads(l) for l in client.log_path.read_text().splitlines()]
    assert len(lines) == 10  # only scored ticks are logged
    assert {"ts", "machine", "risk_score", "alert", "model", "dataset_id"} <= set(lines[0])
    assert lines[0]["ts"] == 1.5 and lines[0]["machine"] == "a"


def test_metrics_endpoint_counts_activity(client, raw_machine):
    raw = client.get("/model").json()["raw_metrics"]
    for _, r in raw_machine.head(40).iterrows():
        client.post("/ingest", json={"machine": "a", "metrics": _tick(r, raw)})
    client.post("/ingest", json={"machine": "a", "metrics": {}})
    text = client.get("/metrics").text
    assert 'iew_risk_score{machine="a"}' in text
    assert 'iew_http_requests_total{path="/ingest",status="422"} 1.0' in text
    assert "iew_warmup_ticks_total 30.0" in text
    assert "iew_predict_latency_seconds_count 40.0" in text
    assert 'iew_model_info{' in text


def test_service_without_model_reports_503(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with TestClient(create_app()) as c:
        r = c.get("/health")
        assert r.status_code == 503 and "MODEL_PATH" in r.json()["detail"]
        assert c.post("/ingest", json={"machine": "a", "metrics": {}}).status_code == 503
        assert c.get("/metrics").status_code == 200  # still scrapeable


def test_model_loaded_from_env_path(trained, monkeypatch):
    _, summary, _ = trained
    monkeypatch.setenv("MODEL_PATH", summary["bundle_path"])
    with TestClient(create_app()) as c:
        assert c.get("/health").json()["source"].startswith("file:")
    model, source = load_model_from_env()
    assert model.dataset_id == summary["dataset_id"] and source.startswith("file:")


def test_model_loaded_from_registry_alias(small_cfg, tmp_path):
    from mlflow import MlflowClient

    from iew.models.train import REGISTERED_NAME

    dataset = build_dataset(small_cfg, log=lambda *_: None)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    summary = run_training(dataset, only=["zscore_baseline", "logistic"], tracking_uri=uri,
                           out_dir=tmp_path / "models", log=lambda *_: None)
    MlflowClient(uri).set_registered_model_alias(REGISTERED_NAME, "champion", summary["registered_version"])
    model, source = load_from_registry(uri, "champion")
    assert model.dataset_id == summary["dataset_id"]
    assert source == f"registry:{REGISTERED_NAME}/v{summary['registered_version']}@champion"
    with pytest.raises(Exception):
        load_from_registry(uri, "does-not-exist")
