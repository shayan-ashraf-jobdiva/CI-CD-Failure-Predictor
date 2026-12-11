import json
import time
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from helpers import write_recording, write_sim_config

from iew.config import load_config
from iew.data import build_dataset
from iew.mlops.autopilot import Autopilot
from iew.models.bundle import IncidentModel
from iew.models.gate import evaluate_gate, load_gate_config, promote
from iew.models.train import run_training
from iew.serve.app import create_app
from iew.serve.dashboard import autopilot_summary
from iew.sim.collector import FEATURE_COLUMNS

GATE_TEXT = "min_test_pr_auc: 0.50\nmin_lift_over_baseline: 0.0\nmin_ratio_to_base_rate: 2.0\nmax_val_test_gap: 0.30\n"


def write_logs(recording, logs_dir, n=600):
    """Prediction + outcome logs as the API and the replay write them, from a recording's rows."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    preds, outs = logs_dir / "predictions.jsonl", logs_dir / "outcomes.jsonl"
    with open(preds, "w") as p, open(outs, "w") as o:
        for csv in sorted(recording.glob("svc-*.csv")):
            df = pd.read_csv(csv)
            # scores of a model that works: high when a violation starts within the next 30 ticks
            soon = df["slo_violation"][::-1].rolling(30, min_periods=1).max()[::-1].shift(-1, fill_value=0)
            df = df.assign(score=soon * 5.0 - 2.5).iloc[-n:]
            for _, row in df.iterrows():
                ts, m = float(row["tick"]), csv.stem
                p.write(json.dumps({"ts": ts, "machine": m, "risk_score": float(row["score"]), "alert": bool(row["score"] > 0),
                                    "metrics": {c: float(row[c]) for c in FEATURE_COLUMNS}}) + "\n")
                o.write(json.dumps({"ts": ts, "machine": m, "slo_violation": int(row["slo_violation"])}) + "\n")
    return preds, outs


@pytest.fixture
def plant(tmp_path, monkeypatch):
    """A promoted champion, a running API (TestClient) serving it, and a factory for autopilots."""
    gate = tmp_path / "gate.yaml"
    gate.write_text(GATE_TEXT)
    old = write_recording(tmp_path / "old", seed=0)
    cfg = write_sim_config(tmp_path / "sim.yaml", tmp_path / "processed", old)
    dataset = build_dataset(load_config(cfg), log=lambda *_: None)
    models = tmp_path / "models"
    summary = run_training(dataset, mlflow_enabled=False, out_dir=models / "challengers", log=lambda *_: None)
    promote(summary, evaluate_gate(summary, load_gate_config(gate)), models)
    monkeypatch.setenv("MODEL_PATH", str(models / "champion.joblib"))
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    drifted = write_recording(tmp_path / "new", seed=3, shift=6.0)
    with TestClient(create_app()) as client:
        def make(token="secret", **kw):
            preds, outs = tmp_path / "logs" / "predictions.jsonl", tmp_path / "logs" / "outcomes.jsonl"
            return Autopilot(api="", new_raw_dir=drifted, admin_token=token, base_config=cfg, models_dir=models,
                             gate_config=gate, pred_log=preds, outcomes=outs, monitor_out=tmp_path / "logs" / "monitor.json",
                             history=tmp_path / "logs" / "autopilot.jsonl", mlflow_enabled=False, http=client,
                             log=lambda *_: None, **kw)
        yield SimpleNamespace(tmp=tmp_path, models=models, dataset=dataset, client=client, drifted=drifted, make=make,
                              champion_bytes=(models / "champion.joblib").read_bytes())


def test_waits_until_there_is_traffic(plant):
    rec = plant.make().cycle()
    assert rec["action"] == "waiting" and "waiting for traffic" in rec["summary"]


def test_no_drift_means_no_retrain(plant):
    write_logs(write_recording(plant.tmp / "same", seed=7), plant.tmp / "logs")
    rec = plant.make().cycle()
    assert rec["action"] == "healthy" and "retrain" not in rec
    assert (plant.models / "champion.joblib").read_bytes() == plant.champion_bytes


def test_drift_retrains_deploys_and_verifies(plant):
    preds, _ = write_logs(plant.drifted, plant.tmp / "logs")
    before = plant.client.get("/model").json()["dataset_id"]
    rec = plant.make().cycle()
    assert rec["action"] == "deployed", rec
    new_id = rec["retrain"]["new_dataset_id"]
    assert new_id != before and rec["deploy"]["dataset_id"] == new_id
    assert plant.client.get("/model").json()["dataset_id"] == new_id  # the running API now serves the new champion
    assert IncidentModel.load(plant.models / "champion.joblib").dataset_id == new_id
    assert not preds.exists() and rec["rotated_log"]  # next monitor judges the new model on its own traffic
    hist = [json.loads(x) for x in (plant.tmp / "logs" / "autopilot.jsonl").read_text().splitlines()]
    assert hist[-1]["action"] == "deployed"
    s = autopilot_summary(str(plant.tmp / "logs" / "autopilot.jsonl"))
    assert s["available"] and s["deployments"] == 1 and s["summary"].startswith("DEPLOYED")


def test_failed_deploy_rolls_back_to_previous_champion(plant):
    write_logs(plant.drifted, plant.tmp / "logs")
    rec = plant.make(token="wrong").cycle()  # the reload is refused, so the new model never goes live
    assert rec["action"] == "rolled_back" and "401" in rec["deploy"]["error"]
    assert (plant.models / "champion.joblib").read_bytes() == plant.champion_bytes  # files restored
    assert json.loads((plant.models / "champion.json").read_text())["dataset_id"] == plant.dataset.name
    assert plant.client.get("/model").json()["dataset_id"] == plant.dataset.name  # still serving the old champion


def test_cooldown_blocks_back_to_back_retrains_even_across_runs(plant):
    write_logs(plant.drifted, plant.tmp / "logs")
    pilot = plant.make(cooldown_s=3600)
    pilot.last_retrain = time.time()
    assert pilot.cycle()["action"] == "cooldown"
    (plant.tmp / "logs" / "autopilot.jsonl").write_text(json.dumps(
        {"time_utc": "2999-01-01T00:00:00+00:00", "action": "rejected", "retrain": {}, "seconds": 1}) + "\n")
    rec = plant.make(cooldown_s=3600).cycle()  # a fresh process (e.g. cron --once) reads the last retrain time
    assert rec["action"] == "cooldown"
    assert (plant.models / "champion.joblib").read_bytes() == plant.champion_bytes


def test_dry_run_never_deploys(plant):
    write_logs(plant.drifted, plant.tmp / "logs")
    rec = plant.make(dry_run=True).cycle()
    assert rec["action"] == "dry_run"
    assert plant.client.get("/model").json()["dataset_id"] == plant.dataset.name
