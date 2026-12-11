import json

import pandas as pd
import pytest
from helpers import write_recording, write_sim_config
from test_autopilot import plant, write_logs  # noqa: F401  (fixtures/helpers)
from test_monitor import _serve_recording, champion  # noqa: F401

from iew.config import load_config
from iew.data import build_dataset
from iew.mlops.live_data import logs_to_recording

MACHINES = ("svc-1", "svc-2")


def _write_obs(path, n=500, first_violation=None, machines=MACHINES, with_metrics=True):
    with open(path, "w") as fh:
        for i in range(n):
            for m in machines:
                v = int(first_violation is not None and first_violation <= i < first_violation + 20)
                rec = {"ts": float(i), "machine": m, "slo_violation": v}
                if with_metrics:
                    rec["metrics"] = {"a": float(i), "b": float(i) * 2}
                fh.write(json.dumps(rec) + "\n")


def test_converts_observation_log_with_every_tick(tmp_path):
    obs = tmp_path / "obs.jsonl"
    _write_obs(obs, n=500, first_violation=300)
    info = logs_to_recording(tmp_path / "unused.jsonl", obs, tmp_path / "rec")
    assert info["machines"] == 2 and info["rows"] == 1000 and info["ref_rows"] == 140  # capped at max_ref_rows
    df = pd.read_csv(tmp_path / "rec" / "svc-1.csv")
    assert len(df) == 500 and df["tick"].tolist() == list(range(500))  # warm-up ticks included, none dropped
    assert list(df.columns) == ["tick", "a", "b", "slo_p95", "slo_err", "slo_violation"]
    assert df["slo_violation"].sum() == 20
    meta = json.loads((tmp_path / "rec" / "meta.json").read_text())
    assert meta["machines"] == ["svc-1", "svc-2"] and meta["ref_s"] == 140.0 and meta["feature_columns"] == ["a", "b"]


def test_refuses_without_an_incident_free_reference(tmp_path):
    obs = tmp_path / "obs.jsonl"
    _write_obs(obs, n=300, first_violation=50)  # incident after only 50 clean rows
    with pytest.raises(ValueError, match="incident-free reference"):
        logs_to_recording(tmp_path / "x.jsonl", obs, tmp_path / "rec")


def test_empty_logs_are_reported_not_crashed(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError):
        logs_to_recording(empty, empty, tmp_path / "rec")


def test_ticks_without_matching_outcome_are_dropped_in_fallback(tmp_path):
    preds, outs = tmp_path / "p.jsonl", tmp_path / "o.jsonl"
    with open(preds, "w") as fh:
        for i in range(300):
            fh.write(json.dumps({"ts": float(i), "machine": "m", "metrics": {"a": 1.0, "b": 2.0}}) + "\n")
    with open(outs, "w") as fh:
        for i in range(0, 300, 2):  # only even ticks have an outcome
            fh.write(json.dumps({"ts": float(i), "machine": "m", "slo_violation": 0}) + "\n")
    info = logs_to_recording(preds, outs, tmp_path / "rec", min_ref_rows=100)
    assert info["rows"] == 150


def test_converted_live_logs_build_a_trainable_dataset(champion, tmp_path):  # noqa: F811
    """The whole point: what the API saw can be turned back into training data."""
    raw = write_recording(champion.tmp / "live", seed=11, shift=6.0)
    pred, out = _serve_recording(champion, raw, "live")
    # outcome log with raw metrics, as start_app / the feeder write it
    frames = {m: pd.read_csv(raw / f"{m}.csv") for m in MACHINES}
    metrics = [c for c in frames["svc-1"].columns if c not in ("tick", "slo_p95", "slo_err", "slo_violation")]
    with open(tmp_path / "obs.jsonl", "w") as fh:
        for i in range(len(frames["svc-1"])):
            for m, df in frames.items():
                r = df.iloc[i]
                fh.write(json.dumps({"ts": float(i), "machine": m, "slo_violation": int(r["slo_violation"]),
                                     "metrics": {k: float(r[k]) for k in metrics}}) + "\n")
    info = logs_to_recording(pred, tmp_path / "obs.jsonl", tmp_path / "rec")
    assert info["ref_rows"] >= 100
    cfg = write_sim_config(tmp_path / "sim.yaml", tmp_path / "processed", tmp_path / "rec")
    dataset = build_dataset(load_config(cfg), log=lambda *_: None)
    manifest = json.loads((dataset / "manifest.json").read_text())
    assert manifest["splits"]["train"]["positives"] > 0 and manifest["splits"]["test"]["positives"] > 0


def _with_metrics(recording, logs_dir):
    """write_logs() plus the raw metrics in the outcome log, as start_app.py / the feeder write it."""
    preds, outs = write_logs(recording, logs_dir, n=2400)
    from iew.sim.collector import FEATURE_COLUMNS
    with open(outs, "w") as fh:
        for csv in sorted(recording.glob("svc-*.csv")):
            df = pd.read_csv(csv)
            for _, r in df.iterrows():
                fh.write(json.dumps({"ts": float(r["tick"]), "machine": csv.stem, "slo_violation": int(r["slo_violation"]),
                                     "metrics": {c: float(r[c]) for c in FEATURE_COLUMNS}}) + "\n")
    return preds, outs


def test_autopilot_waits_when_live_data_is_too_short(plant):  # noqa: F811
    _with_metrics(plant.drifted, plant.tmp / "logs")
    rec = plant.make(from_live_logs=True, min_live_ticks=5000, live_dir=plant.tmp / "live").cycle()
    assert rec["action"] == "waiting_for_data" and "collecting live data" in rec["summary"]
    assert (plant.models / "champion.joblib").read_bytes() == plant.champion_bytes  # nothing retrained or changed


def test_autopilot_retrains_on_live_logs_when_enough(plant):  # noqa: F811
    _with_metrics(plant.drifted, plant.tmp / "logs")
    rec = plant.make(from_live_logs=True, min_live_ticks=1000, live_dir=plant.tmp / "live").cycle()
    assert rec["live_data"]["ticks_per_machine"] == 2400
    assert (plant.tmp / "live" / "meta.json").exists()  # the retrain consumed the converted live logs
    assert rec["action"] in {"deployed", "rejected"} and rec["retrain"]["new_dataset_id"]
