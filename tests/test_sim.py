import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from iew.config import Config
from iew.data import build_dataset, load_manifest, load_split
from iew.data.sim import close_gaps, load_faults, load_machine
from iew.sim.analysis import attach_faults, by_fault_kind, incident_table
from iew.sim.app import create_app
from iew.sim.collector import FEATURE_COLUMNS, SLO_COLUMNS, RateTracker, parse_metrics
from iew.sim.faults import ABRUPT_KIND, ALL_KINDS, FaultSpec, make_schedule


# ------------------------------------------------------------------ fault model
def test_intensity_ramp_hold_clear():
    f = FaultSpec("memory_leak", start_s=10, ramp_s=20, hold_s=10)
    assert f.intensity(5) == 0
    assert f.intensity(10) == 0
    assert f.intensity(20) == pytest.approx(0.5)
    assert f.intensity(30) == 1.0
    assert f.intensity(39.9) == 1.0
    assert f.intensity(40) == 0
    assert f.end_s == 40


def test_abrupt_fault_is_instant():
    f = FaultSpec(ABRUPT_KIND, 0, 0, 5)
    assert f.intensity(0) == 1.0 and f.intensity(5) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(kind="nope", start_s=0, ramp_s=1, hold_s=1),
        dict(kind="memory_leak", start_s=0, ramp_s=-1, hold_s=1),
        dict(kind="memory_leak", start_s=0, ramp_s=1, hold_s=0),
        dict(kind=ABRUPT_KIND, start_s=0, ramp_s=5, hold_s=1),
    ],
)
def test_invalid_fault_specs(kwargs):
    with pytest.raises(ValueError):
        FaultSpec(**kwargs)


def test_schedule_properties():
    specs = make_schedule(seed=3, duration_s=2400, ref_s=300)
    assert len(specs) > 15
    assert specs[0].start_s > 300  # fault-free reference period respected
    assert all(a.end_s < b.start_s for a, b in zip(specs, specs[1:]))  # no overlap, recovery gap between
    assert specs[-1].end_s < 2400
    assert {s.kind for s in specs} <= set(ALL_KINDS)
    assert make_schedule(3, 2400, 300) == specs  # reproducible
    assert make_schedule(4, 2400, 300) != specs


def test_schedule_mixes_abrupt_and_gradual():
    kinds = [s.kind for s in make_schedule(seed=0, duration_s=20000, ref_s=300)]
    share = kinds.count(ABRUPT_KIND) / len(kinds)
    assert 0.1 < share < 0.3
    assert len(set(kinds)) == len(ALL_KINDS)


# ------------------------------------------------------------------ service
@pytest.fixture
def client():
    with TestClient(create_app(seed=1, background=False)) as c:
        yield c


def _post(client, kind, ramp=0, hold=60):
    return client.post("/admin/fault", json={"kind": kind, "ramp_s": ramp, "hold_s": hold})


def test_healthy_service_returns_200_and_exposes_metrics(client):
    assert all(client.get(r).status_code == 200 for r in ["/search", "/checkout"] * 5)
    text = client.get("/metrics").text
    for name in ["shop_requests_total", "shop_request_duration_seconds_count", "shop_db_pool_in_use",
                 "shop_process_rss_bytes", "shop_slo_violation", "shop_event_loop_lag_seconds"]:
        assert name in text


def test_error_burst_produces_errors_and_slo_violation(client):
    for _ in range(30):
        client.get("/search")
    assert _post(client, "error_burst").status_code == 200
    codes = [client.get("/search").status_code for _ in range(60)]
    assert 0.4 < codes.count(500) / 60 < 0.8  # ~60% error probability at full intensity
    metrics = parse_metrics(client.get("/metrics").text)
    assert metrics["slo_violation"] == 1.0 and metrics["slo_err"] > 0.05


def test_abrupt_outage_only_breaks_checkout(client):
    _post(client, ABRUPT_KIND)
    assert client.get("/checkout").status_code == 503
    assert client.get("/search").status_code == 200


def test_clear_restores_service(client):
    _post(client, ABRUPT_KIND)
    client.post("/admin/clear")
    assert client.get("/checkout").status_code == 200
    assert client.get("/admin/state").json()["fault"] is None


def test_invalid_fault_rejected(client):
    assert client.post("/admin/fault", json={"kind": "bogus", "hold_s": 5}).status_code == 422
    assert client.post("/admin/fault", json={"hold_s": 5}).status_code == 422


def test_ground_truth_not_leaked_in_metrics(client):
    _post(client, "memory_leak", ramp=10)
    text = client.get("/metrics").text.lower()
    assert "fault" not in text and "intensity" not in text


# ------------------------------------------------------------------ collector
def test_rate_tracker_converts_counters_to_rates(client):
    tracker = RateTracker()
    for _ in range(10):
        client.get("/search")
    tracker.update(parse_metrics(client.get("/metrics").text))
    for _ in range(7):
        client.get("/checkout")
    row = tracker.update(parse_metrics(client.get("/metrics").text))
    assert row["req_rate"] == 7 and row["err_rate"] == 0
    assert row["lat_mean"] > 0
    assert set(FEATURE_COLUMNS + SLO_COLUMNS) <= set(row)


def test_rate_tracker_keeps_latency_when_idle(client):
    tracker = RateTracker()
    client.get("/search")
    tracker.update(parse_metrics(client.get("/metrics").text))
    client.get("/search")
    busy = tracker.update(parse_metrics(client.get("/metrics").text))
    idle = tracker.update(parse_metrics(client.get("/metrics").text))
    assert idle["req_rate"] == 0 and idle["lat_mean"] == busy["lat_mean"]


# ------------------------------------------------------------------ loader / pipeline integration
def test_close_gaps():
    lab = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0])
    assert close_gaps(lab, 2).tolist() == [0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0]
    assert close_gaps(lab, 0).tolist() == lab.tolist()
    assert close_gaps(np.zeros(5), 3).tolist() == [0] * 5


def _fake_recording(root, n_ticks=2400, ref_s=400, seed=0):
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    machines, faults = ["svc-1", "svc-2"], []
    for m in machines:
        base = {c: rng.normal(10, 1, n_ticks) for c in FEATURE_COLUMNS}
        slo = np.zeros(n_ticks)
        for onset in range(ref_s + 150, n_ticks - 100, 150):
            base["inflight"][onset - 40 : onset] += np.linspace(0, 8, 40)  # precursor
            slo[onset : onset + 25] = 1
            faults.append({"machine": m, "kind": "latency_creep", "start_s": onset - 40, "ramp_s": 40, "hold_s": 25, "end_s": onset + 25})
        df = pd.DataFrame({"tick": np.arange(n_ticks), **base})
        df["slo_p95"], df["slo_err"], df["slo_violation"] = 0.1, 0.0, slo
        df.to_csv(root / f"{m}.csv", index=False)
    pd.DataFrame(faults).to_csv(root / "faults.csv", index=False)
    (root / "meta.json").write_text(json.dumps({
        "machines": machines, "tick_s": 1.0, "ref_s": ref_s, "duration_s": n_ticks,
        "feature_columns": FEATURE_COLUMNS, "slo_columns": SLO_COLUMNS,
    }))


@pytest.fixture
def sim_cfg(tmp_path):
    raw = tmp_path / "raw"
    _fake_recording(raw)
    return Config.from_dict({
        "data": {"source": "sim", "raw_dir": str(raw), "processed_dir": str(tmp_path / "out"), "sample_interval_s": 1},
        "labels": {"horizon_min": 30, "min_incident_len": 3},
        "features": {"windows": [5, 15, 60]},
    })


def test_load_machine_schema_and_label(sim_cfg):
    df = load_machine(sim_cfg.data.raw_dir, "svc-1")
    assert not {"slo_p95", "slo_err", "slo_violation"} & set(df.columns)  # SLO columns never become features
    assert list(df.columns[5:]) == FEATURE_COLUMNS
    assert (df.loc[df["segment"] == "normal_ref", "label"] == 0).all()
    assert df["label"].sum() > 0 and df["timestamp"].is_monotonic_increasing


def test_interval_mismatch_is_rejected(sim_cfg):
    with pytest.raises(ValueError, match="tick_s"):
        load_machine(sim_cfg.data.raw_dir, "svc-1", interval_s=5)


def test_build_dataset_from_recording(sim_cfg):
    out = build_dataset(sim_cfg, log=lambda *_: None)
    m = load_manifest(out)
    assert set(m["machines"]) == {"svc-1", "svc-2"}
    assert all(m["splits"][s]["positives"] > 0 for s in ("train", "val", "test"))
    train = load_split(out, "train")
    assert train.loc[train["y"] == 1, "inflight__delta_15"].mean() > train.loc[train["y"] == 0, "inflight__delta_15"].mean()


def test_missing_recording_gives_helpful_error(tmp_path):
    cfg = Config.from_dict({"data": {"source": "sim", "raw_dir": str(tmp_path / "none"), "processed_dir": str(tmp_path / "o"), "sample_interval_s": 1}})
    with pytest.raises(FileNotFoundError, match="iew.sim.fleet"):
        build_dataset(cfg, log=lambda *_: None)


# ------------------------------------------------------------------ analysis
def test_incident_table_and_fault_attribution(sim_cfg):
    out = build_dataset(sim_cfg, log=lambda *_: None)
    test = load_split(out, "test")
    perfect = test["y"].to_numpy().astype(float)  # an oracle scorer warns about every incident
    inc = incident_table(test, perfect, 0.5, interval_s=1)
    assert inc["warned"].all() and inc["lead_s"].between(1, 30).all()
    inc = attach_faults(inc, load_faults(sim_cfg.data.raw_dir))
    assert (inc["kind"] == "latency_creep").all()
    table = by_fault_kind(inc)
    assert table.loc["latency_creep", "recall"] == 1.0

    silent = incident_table(test, np.zeros(len(test)), 0.5, interval_s=1)
    assert not silent["warned"].any() and silent["lead_s"].isna().all()


def test_unmatched_incident_is_reported():
    inc = pd.DataFrame({"machine": ["a"], "onset": [pd.Timestamp("2020-01-01 00:10:00")], "warned": [True], "lead_s": [5.0]})
    faults = pd.DataFrame({"machine": ["a"], "kind": ["memory_leak"],
                           "start_ts": [pd.Timestamp("2020-01-01 00:00:00")], "end_ts": [pd.Timestamp("2020-01-01 00:01:00")]})
    assert attach_faults(inc, faults)["kind"].iloc[0] == "unmatched"


def test_chance_recall_reflects_window_length_and_fpr():
    inc = pd.DataFrame({
        "kind": ["a", "a", "b"], "warned": [True, False, True],
        "lead_s": [5.0, np.nan, 2.0], "n_rows": [10, 10, 1],
    })
    table = by_fault_kind(inc, fpr=0.1)
    assert table.loc["a", "chance_recall"] == pytest.approx(1 - 0.9**10)
    assert table.loc["b", "chance_recall"] == pytest.approx(0.1)
    assert table.loc["a", "recall"] == 0.5
    assert (by_fault_kind(inc, fpr=0.0)["chance_recall"] == 0).all()
    assert "chance_recall" not in by_fault_kind(inc).columns


def test_incident_table_counts_rows_per_incident(sim_cfg):
    out = build_dataset(sim_cfg, log=lambda *_: None)
    test = load_split(out, "test")
    inc = incident_table(test, np.zeros(len(test)), 0.5, interval_s=1)
    assert inc["n_rows"].sum() == int((test["y"] == 1).sum())
