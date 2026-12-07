import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from iew.data import build_dataset
from iew.models.gate import DEFAULTS, evaluate_gate, load_gate_config, promote
from iew.models.train import run_training

ROOT = Path(__file__).resolve().parents[1]


def _summary(champ="logistic", pr=0.67, base_pr=0.21, rate=0.21, val_pr=0.80, bundle="x.joblib"):
    def res(p, v):
        return {"val": {"pr_auc": v}, "test": {"pr_auc": p, "positive_rate": rate, "roc_auc": 0.8}}
    return {"champion": champ, "dataset_id": "abc123", "bundle_path": bundle, "registered_version": None,
            "results": {"zscore_baseline": res(base_pr, base_pr), champ: res(pr, val_pr)} if champ != "zscore_baseline"
            else {"zscore_baseline": res(pr, val_pr)}}


def _failed(checks):
    return {c.name for c in checks if not c.passed}


def test_good_model_passes():
    assert not _failed(evaluate_gate(_summary(), DEFAULTS))


def test_low_absolute_pr_auc_fails():
    assert "min_test_pr_auc" in _failed(evaluate_gate(_summary(pr=0.40, base_pr=0.1, rate=0.05), DEFAULTS))


def test_must_beat_baseline():
    assert "min_lift_over_baseline" in _failed(evaluate_gate(_summary(pr=0.60, base_pr=0.55), DEFAULTS))


def test_baseline_champion_never_passes():
    assert "beats_baseline" in _failed(evaluate_gate(_summary(champ="zscore_baseline", pr=0.9), DEFAULTS))


def test_near_chance_model_fails_base_rate_check():
    # PR-AUC 0.55 looks fine in absolute terms but is barely above a 50% base rate
    assert "min_ratio_to_base_rate" in _failed(evaluate_gate(_summary(pr=0.55, base_pr=0.1, rate=0.50, val_pr=0.55), DEFAULTS))


def test_large_val_test_gap_fails():
    assert "max_val_test_gap" in _failed(evaluate_gate(_summary(pr=0.60, val_pr=0.95), DEFAULTS))


def test_nan_metric_fails_closed():
    assert _failed(evaluate_gate(_summary(pr=float("nan")), DEFAULTS))


def test_config_loading(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text("min_test_pr_auc: 0.9\n")
    assert load_gate_config(p)["min_test_pr_auc"] == 0.9 and load_gate_config(p)["max_val_test_gap"] == DEFAULTS["max_val_test_gap"]
    p.write_text("min_test_pr: 0.9\n")
    with pytest.raises(ValueError, match="Unknown"):
        load_gate_config(p)
    assert load_gate_config(ROOT / "configs" / "gate.yaml")  # shipped config parses


def test_promote_copies_bundle_and_records_provenance(tmp_path):
    bundle = tmp_path / "m.joblib"
    bundle.write_bytes(b"model-bytes")
    summary = _summary(bundle=str(bundle))
    dest = promote(summary, evaluate_gate(summary, DEFAULTS), tmp_path)
    assert dest.read_bytes() == b"model-bytes"
    meta = json.loads((tmp_path / "champion.json").read_text())
    assert meta["dataset_id"] == "abc123" and all(g["passed"] for g in meta["gate"])


def test_cli_exit_codes(tmp_path):
    bundle = tmp_path / "m.joblib"
    bundle.write_bytes(b"x")
    good, bad = _summary(bundle=str(bundle)), _summary(pr=0.3, base_pr=0.25)
    for name, s, rc in (("good", good, 0), ("bad", bad, 1)):
        (tmp_path / f"{name}.json").write_text(json.dumps(s))
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "model_gate.py"), "--summary", str(tmp_path / f"{name}.json"),
             "--config", str(ROOT / "configs" / "gate.yaml"), "--promote", "--models-dir", str(tmp_path)],
            capture_output=True, text=True)
        assert proc.returncode == rc, proc.stdout + proc.stderr
    assert (tmp_path / "champion.joblib").exists()  # only the passing run promoted


def test_trained_synthetic_model_passes_the_gate(small_cfg, tmp_path):
    dataset = build_dataset(small_cfg, log=lambda *_: None)
    summary = run_training(dataset, mlflow_enabled=False, out_dir=tmp_path, log=lambda *_: None)
    assert not _failed(evaluate_gate(copy.deepcopy(summary), DEFAULTS))
