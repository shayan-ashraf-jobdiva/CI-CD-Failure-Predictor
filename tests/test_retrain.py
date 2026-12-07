import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from helpers import write_recording, write_sim_config

from iew.config import load_config
from iew.data import build_dataset
from iew.mlops.retrain import retrain
from iew.models.bundle import IncidentModel
from iew.models.gate import evaluate_gate, load_gate_config, promote
from iew.models.train import run_training
from iew.serve.app import create_app

# The toy recording is so easy that the z-score baseline already scores ~0.9 PR-AUC, so the production
# "must beat the baseline by 0.2" rule cannot be met; keep the other gate rules and relax only the lift.
GATE_TEXT = "min_test_pr_auc: 0.50\nmin_lift_over_baseline: 0.0\nmin_ratio_to_base_rate: 2.0\nmax_val_test_gap: 0.30\n"


@pytest.fixture
def world(tmp_path):
    GATE = tmp_path / "gate.yaml"
    GATE.write_text(GATE_TEXT)
    """Champion trained on an 'old' recording, plus helpers to retrain on new recordings."""
    old = write_recording(tmp_path / "old", seed=0)
    cfg = write_sim_config(tmp_path / "sim.yaml", tmp_path / "processed", old)
    dataset = build_dataset(load_config(cfg), log=lambda *_: None)
    models = tmp_path / "models"
    summary = run_training(dataset, mlflow_enabled=False, out_dir=models / "challengers", log=lambda *_: None)
    promote(summary, evaluate_gate(summary, load_gate_config(GATE)), models)

    def run(new_dir, **kw):
        kw.setdefault("gate_config", GATE)
        return retrain(new_dir, base_config=cfg, champion_path=models / "champion.joblib", models_dir=models,
                       previous_dataset=dataset, mlflow_enabled=False, log=lambda *_: None, **kw)

    return SimpleNamespace(tmp=tmp_path, models=models, dataset=dataset, run=run, champion=models / "champion.joblib",
                           champion_bytes=(models / "champion.joblib").read_bytes())


def test_drifted_data_promotes_challenger_and_archives_old_champion(world):
    new = write_recording(world.tmp / "new", seed=3, shift=6.0)
    d = world.run(new)
    assert d["decision"] == "promote", d["reasons"]
    assert d["new_test"]["challenger"]["pr_auc"] > d["new_test"]["champion"]["pr_auc"] + 0.02  # challenger clears the promotion margin
    assert world.champion.read_bytes() != world.champion_bytes  # champion replaced
    archived = list((world.models / "archive").glob("champion-*.joblib"))
    assert len(archived) == 1 and archived[0].read_bytes() == world.champion_bytes
    assert IncidentModel.load(world.champion).dataset_id == d["new_dataset_id"]
    record = json.loads(open(d["decision_file"]).read())
    assert record["decision"] == "promote" and record["previous_test"]["champion"] is not None
    assert json.loads((world.models / "champion.json").read_text())["dataset_id"] == d["new_dataset_id"]


def test_insufficient_improvement_keeps_champion(world):
    same = write_recording(world.tmp / "same", seed=5)  # no drift: the old champion is still fine
    d = world.run(same, margin=0.5)  # an impossible bar for the challenger
    assert d["decision"] == "reject" and any("does not beat" in r for r in d["reasons"])
    assert world.champion.read_bytes() == world.champion_bytes  # untouched
    assert not (world.models / "archive").exists()
    assert json.loads(open(d["decision_file"]).read())["decision"] == "reject"  # rejections are recorded too


def test_failing_the_quality_gate_blocks_promotion(world, tmp_path):
    strict = tmp_path / "strict.yaml"
    strict.write_text("min_test_pr_auc: 0.9999\n")
    new = write_recording(world.tmp / "new", seed=3, shift=6.0)
    d = world.run(new, gate_config=strict)
    assert d["decision"] == "reject" and any("min_test_pr_auc" in r for r in d["reasons"])
    assert world.champion.read_bytes() == world.champion_bytes


def test_dry_run_changes_nothing(world):
    new = write_recording(world.tmp / "new", seed=3, shift=6.0)
    d = world.run(new, dry_run=True)
    assert d["decision"] == "promote" and d["dry_run"]
    assert world.champion.read_bytes() == world.champion_bytes
    assert not (world.models / "archive").exists()


def test_hot_reload_swaps_model_without_restart(world, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(world.champion))
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    new = write_recording(world.tmp / "new", seed=3, shift=6.0)
    before = IncidentModel.load(world.champion).dataset_id
    with TestClient(create_app()) as c:
        assert c.get("/model").json()["dataset_id"] == before
        d = world.run(new)
        assert d["decision"] == "promote"
        assert c.post("/admin/reload").status_code == 401  # token required
        assert c.post("/admin/reload", headers={"X-Admin-Token": "wrong"}).status_code == 401
        r = c.post("/admin/reload", headers={"X-Admin-Token": "secret"}).json()
        assert r["previous"]["dataset_id"] == before and r["current"]["dataset_id"] == d["new_dataset_id"]
        assert r["kept_machine_history"] is True  # same input contract, so per-machine buffers survive
        assert c.get("/model").json()["dataset_id"] == d["new_dataset_id"]
        assert f'dataset_id="{before}"' not in c.get("/metrics").text  # old model no longer advertised


def test_reload_disabled_without_admin_token(world, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(world.champion))
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    with TestClient(create_app()) as c:
        assert c.post("/admin/reload", headers={"X-Admin-Token": "anything"}).status_code == 403
