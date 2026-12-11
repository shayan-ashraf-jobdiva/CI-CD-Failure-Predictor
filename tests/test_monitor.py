import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from helpers import ROOT, write_recording, write_sim_config

from iew.config import load_config
from iew.data import build_dataset
from iew.mlops.monitor import Policy, decide, drift_report, join_logs, performance_report, psi, run_monitor
from iew.models.bundle import IncidentModel
from iew.models.gate import evaluate_gate, load_gate_config, promote
from iew.models.train import run_training
from iew.serve.app import create_app


# ------------------------------------------------------------------ PSI / drift
def test_psi_small_for_same_distribution_large_for_shift():
    rng = np.random.default_rng(0)
    a, b, shifted = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000), rng.normal(1.5, 1, 5000)
    assert psi(a, b) < 0.05
    assert psi(a, shifted) > 0.5


def test_psi_handles_constant_reference():
    ref = np.full(500, 3.0)
    assert psi(ref, np.full(100, 3.0)) == 0.0
    assert psi(ref, np.arange(100.0)) > 1.0  # a metric that never moved in training now varies


def _frames(shift=0.0, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 5000), "b": rng.normal(5, 2, 5000), "c": rng.normal(1, 1, 5000)})
    cur = pd.DataFrame({"a": rng.normal(0 + shift, 1, n), "b": rng.normal(5 + shift, 2, n), "c": rng.normal(1, 1, n)})
    return ref, cur


def test_no_drift_on_same_distribution():
    ref, cur = _frames(0.0)
    rep = drift_report(ref, cur, ["a", "b", "c"])
    assert not rep["drift_detected"] and rep["drifted_metrics"] == []


def test_drift_detected_when_enough_metrics_shift():
    ref, cur = _frames(2.5)
    rep = drift_report(ref, cur, ["a", "b", "c"])
    assert rep["drift_detected"] and set(rep["drifted_metrics"]) == {"a", "b"}
    assert rep["drift_share"] == pytest.approx(2 / 3)
    assert rep["metrics"]["a"]["cur_mean"] > rep["metrics"]["a"]["ref_mean"] + 2


def test_single_drifted_metric_is_not_dataset_drift():
    ref, cur = _frames(0.0)
    ref["d"], cur["d"] = ref["c"].to_numpy(), cur["c"].to_numpy()
    cur["a"] += 3  # one of four metrics: share 0.25 is below the 0.3 dataset-level threshold
    rep = drift_report(ref, cur, ["a", "b", "c", "d"])
    assert rep["drifted_metrics"] == ["a"] and not rep["drift_detected"]
    assert rep["drift_share"] == pytest.approx(0.25)


def test_too_little_data_is_not_judged():
    ref, cur = _frames(3.0, n=50)
    rep = drift_report(ref, cur, ["a", "b", "c"])
    assert rep["insufficient_data"] and not rep["drift_detected"]


# ------------------------------------------------------------------ live performance
def _logs(good: bool, n=700, seed=0):
    """One machine; SLO violated for 30 ticks at tick 250 and 500. `good` scores warn 10 ticks ahead."""
    rng = np.random.default_rng(seed)
    slo = np.zeros(n, dtype=int)
    for onset in (250, 500):
        slo[onset : onset + 30] = 1
    score = rng.uniform(0, 0.4, n)
    if good:
        for onset in (250, 500):
            score[onset - 10 : onset] = rng.uniform(0.7, 1.0, 10)
    else:
        score = rng.uniform(0, 1, n)
    preds = pd.DataFrame({"ts": np.arange(n, dtype=float), "machine": "m", "risk_score": score, "alert": score >= 0.5})
    outs = pd.DataFrame({"ts": np.arange(n, dtype=float), "machine": "m", "slo_violation": slo})
    return join_logs(preds.to_dict("records"), outs.to_dict("records"))


STUB = SimpleNamespace(horizon_min=10, threshold=0.5)
LOOSE = Policy(min_positives=5)


def test_performance_good_predictions():
    rep = performance_report(_logs(good=True), STUB, 1.0, LOOSE)
    assert not rep["insufficient_data"]
    assert rep["pr_auc"] > 0.9 and rep["alert_recall"] > 0.9 and rep["n_incidents"] == 2
    assert rep["n_warned"] == 2 and rep["incident_recall"] == 1.0 and rep["median_lead_s"] > 0  # business KPIs
    assert rep["false_alarms_per_machine_hour"] >= 0


def test_performance_random_predictions_are_near_base_rate():
    rep = performance_report(_logs(good=False), STUB, 1.0, LOOSE)
    assert rep["pr_auc"] < 3 * rep["positive_rate"]


def test_newest_ticks_without_known_outcome_are_excluded():
    rep = performance_report(_logs(good=True, n=700), STUB, 1.0, LOOSE)
    assert rep["n_scored"] <= 700 - 10 - 60  # horizon dropped; in-incident rows excluded (2 x 30)


def test_performance_needs_enough_positives():
    assert performance_report(_logs(good=True), STUB, 1.0, Policy(min_positives=500))["insufficient_data"]


def test_join_requires_matching_timestamps():
    p = [{"ts": 1.0, "machine": "m", "risk_score": 0.1, "alert": False}]
    o = [{"ts": 2.0, "machine": "m", "slo_violation": 0}]
    assert join_logs(p, o).empty


# ------------------------------------------------------------------ decision rules
def test_decide_rules():
    quiet = {"drift_detected": False}
    good = {"insufficient_data": False, "pr_auc": 0.65, "positive_rate": 0.2}
    bad = {"insufficient_data": False, "pr_auc": 0.25, "positive_rate": 0.2}
    assert not decide(quiet, good, 0.67)["retrain_recommended"]
    d = decide(quiet, bad, 0.67)
    assert d["performance_degraded"] and d["retrain_recommended"]
    drift = {"drift_detected": True, "drifted_metrics": ["a", "b"], "metrics": {"a": {}, "b": {}, "c": {}}}
    assert decide(drift, good, 0.67)["retrain_recommended"]
    unsure = decide(quiet, {"insufficient_data": True}, 0.67)
    assert not unsure["retrain_recommended"] and not unsure["performance_judged"]


# ------------------------------------------------------------------ end to end with the real API
@pytest.fixture
def champion(tmp_path):
    """A promoted champion trained on a fake recording, plus its dataset directory."""
    raw = write_recording(tmp_path / "old", seed=0)
    cfg_path = write_sim_config(tmp_path / "sim.yaml", tmp_path / "processed", raw)
    dataset = build_dataset(load_config(cfg_path), log=lambda *_: None)
    summary = run_training(dataset, mlflow_enabled=False, out_dir=tmp_path / "models" / "challengers", log=lambda *_: None)
    promote(summary, evaluate_gate(summary, load_gate_config(ROOT / "configs" / "gate.yaml")), tmp_path / "models")
    return SimpleNamespace(dataset=dataset, bundle=tmp_path / "models" / "champion.joblib", cfg=cfg_path, tmp=tmp_path,
                           pr_auc=summary["results"][summary["champion"]]["test"]["pr_auc"])


def _serve_recording(champion, raw_dir, name):
    pred, out = champion.tmp / f"{name}-pred.jsonl", champion.tmp / f"{name}-out.jsonl"
    model = IncidentModel.load(champion.bundle)
    raw = [c for c in model.feature_columns if "__" not in c]
    frames = {m: pd.read_csv(raw_dir / f"{m}.csv") for m in ("svc-1", "svc-2")}
    with TestClient(create_app(model, log_path=str(pred))) as c, open(out, "w") as fh:
        for i in range(len(frames["svc-1"])):
            for m, df in frames.items():
                row = df.iloc[i]
                c.post("/ingest", json={"machine": m, "timestamp": float(i), "metrics": {k: float(row[k]) for k in raw}})
                fh.write(json.dumps({"ts": float(i), "machine": m, "slo_violation": int(row["slo_violation"])}) + "\n")
    return pred, out


def test_monitor_quiet_on_same_distribution(champion):
    raw = write_recording(champion.tmp / "same", seed=7)
    pred, out = _serve_recording(champion, raw, "same")
    rep = run_monitor(champion.dataset, champion.bundle, pred, out, reference_pr_auc=champion.pr_auc)
    assert not rep["drift"]["drift_detected"], rep["drift"]["drifted_metrics"]
    assert not rep["decision"]["retrain_recommended"], rep["decision"]["reasons"]


def test_monitor_flags_drift_and_degradation(champion):
    raw = write_recording(champion.tmp / "shifted", seed=7, shift=6.0)
    pred, out = _serve_recording(champion, raw, "shifted")
    rep = run_monitor(champion.dataset, champion.bundle, pred, out, reference_pr_auc=champion.pr_auc)
    assert rep["drift"]["drift_detected"]
    assert {"inflight", "cpu_pct", "db_pool_in_use"} <= set(rep["drift"]["drifted_metrics"])
    assert rep["decision"]["retrain_recommended"]
    assert rep["performance"]["pr_auc"] < champion.pr_auc  # the shifted data really hurts the old model
