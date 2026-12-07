import pytest
from fastapi.testclient import TestClient

from iew.data import build_dataset
from iew.data.synthetic import make_synthetic
from iew.models.bundle import IncidentModel
from iew.models.train import run_training
from iew.serve.app import create_app
from iew.serve.smoothing import AlertSmoother, SmoothingConfig, smooth_series


def test_default_is_identity():
    raw = [True, False, True, True, False]
    assert smooth_series(raw, SmoothingConfig()) == raw


def test_k_of_n_suppresses_isolated_blips():
    raw = [0, 1, 0, 0, 1, 1, 0, 0, 0, 0]
    out = smooth_series(raw, SmoothingConfig(k=2, n=3))
    assert out == [False, False, False, False, False, True, True, False, False, False]


def test_cooldown_holds_alert_after_condition_ends():
    raw = [1, 1, 0, 0, 0, 0, 0]
    out = smooth_series(raw, SmoothingConfig(k=2, n=2, cooldown=2))
    assert out == [False, True, True, True, False, False, False]  # on at 2nd alert; k-of-n lapses at t=2, cooldown covers t=2,3


def test_state_is_per_instance():
    a, b = AlertSmoother(SmoothingConfig(2, 2)), AlertSmoother(SmoothingConfig(2, 2))
    a.push(True)
    assert a.push(True) is True and b.push(True) is False


@pytest.mark.parametrize("k,n,c", [(0, 3, 0), (4, 3, 0), (1, 1, -1)])
def test_invalid_configs(k, n, c):
    with pytest.raises(ValueError):
        SmoothingConfig(k, n, c)


def test_from_env(monkeypatch):
    monkeypatch.setenv("ALERT_K", "2")
    monkeypatch.setenv("ALERT_N", "4")
    monkeypatch.setenv("ALERT_COOLDOWN", "3")
    assert SmoothingConfig.from_env() == SmoothingConfig(2, 4, 3)


def test_api_serves_smoothed_and_raw_alerts(small_cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("ALERT_K", "3")
    monkeypatch.setenv("ALERT_N", "3")
    dataset = build_dataset(small_cfg, log=lambda *_: None)
    summary = run_training(dataset, mlflow_enabled=False, out_dir=tmp_path, log=lambda *_: None)
    model = IncidentModel.load(summary["bundle_path"])
    raw_df = make_synthetic(n_machines=3, n_minutes=3000, n_metrics=6, n_incidents=6, seed=1)
    machine = raw_df["machine"].iloc[0]
    raw_df = raw_df[raw_df["machine"] == machine]
    with TestClient(create_app(model)) as c:
        assert c.get("/model").json()["smoothing"] == {"k": 3, "n": 3, "cooldown": 0}
        outs = [c.post("/ingest", json={"machine": machine, "metrics": {f"m0{j}": float(r[f"m0{j}"]) for j in range(6)}}).json()
                for _, r in raw_df.head(1500).iterrows()]
    scored = [o for o in outs if o["status"] == "ok"]
    assert any(o["raw_alert"] for o in scored)
    assert all(not o["alert"] or o["raw_alert"] for i, o in enumerate(scored) if i < 2)  # needs 3 consecutive raw alerts
    assert sum(o["alert"] for o in scored) < sum(o["raw_alert"] for o in scored)  # smoothing removed some alerts
