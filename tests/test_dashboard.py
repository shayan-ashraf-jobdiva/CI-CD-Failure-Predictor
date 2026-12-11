import json
import re
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient
from test_serve import _tick, raw_machine, trained  # noqa: F401  (fixtures)

from iew.serve.app import PROBABILITY_SCORERS, WATCH_LEVEL, create_app, display_level, warning_level
from iew.serve.dashboard import monitor_summary


@pytest.fixture
def client(trained, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MONITOR_REPORT", str(tmp_path / "monitor.json"))
    with TestClient(create_app(trained[2], source="test")) as c:
        c.tmp = tmp_path
        yield c


def test_page_is_self_contained_html(client):
    r = client.get("/dashboard")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "Incident Early-Warning" in r.text
    assert not re.search(r"(src|href)=[\"']https?://", r.text)  # no external scripts, styles or fonts
    assert "innerHTML" not in r.text  # machine names are only ever inserted as text


def test_data_before_any_tick(client):
    d = client.get("/dashboard/data").json()
    assert d["machines"] == [] and d["events"] == []
    assert d["monitor"] == {"available": False}
    assert d["model"]["threshold"] is not None and d["model"]["smoothing"]["k"] == 1


def test_machines_warm_up_then_show_scores(client, raw_machine):
    raw = client.get("/model").json()["raw_metrics"]
    for i, (_, row) in enumerate(raw_machine.head(40).iterrows()):
        client.post("/ingest", json={"machine": "web<1>", "metrics": _tick(row, raw)})
        if i == 9:
            warm = client.get("/dashboard/data").json()["machines"][0]
            assert warm["score"] is None and warm["buffered"] == 10 and warm["history"] == []
    m = client.get("/dashboard/data").json()["machines"][0]
    assert m["machine"] == "web<1>"  # returned verbatim as JSON; the page renders it as text
    assert isinstance(m["score"], float) and len(m["history"]) == 10 and m["alert"] in (True, False)
    assert list(m["metrics"]) == raw  # latest raw reading, in contract order, for the live-signal tiles


def test_alerting_machines_sort_first(client, raw_machine):
    raw = client.get("/model").json()["raw_metrics"]
    predictor = client.app.state.predictor
    for name in ("a", "b"):
        for _, row in raw_machine.head(31).iterrows():
            client.post("/ingest", json={"machine": name, "metrics": _tick(row, raw)})
    predictor.recent["b"][-1] = (9.0, True)  # force b into the alert state
    names = [m["machine"] for m in client.get("/dashboard/data").json()["machines"]]
    assert names == ["b", "a"]


def test_swap_is_recorded_and_clears_old_scores(client, trained, raw_machine):  # noqa: F811
    raw = client.get("/model").json()["raw_metrics"]
    for _, row in raw_machine.head(35).iterrows():
        client.post("/ingest", json={"machine": "a", "metrics": _tick(row, raw)})
    assert client.get("/dashboard/data").json()["machines"][0]["history"]
    client.app.state.predictor.swap(trained[2], "reloaded")
    d = client.get("/dashboard/data").json()
    assert d["machines"][0]["history"] == [] and "model swapped" in d["events"][0]["text"]


def test_monitor_summary_reads_report(tmp_path):
    report = {
        "created_utc": "2026-12-01T00:00:00+00:00", "model": {"name": "logistic", "dataset_id": "abc"},
        "reference_pr_auc": 0.67, "n_predictions": 100,
        "drift": {"drift_share": 0.7, "drifted_metrics": ["a", "b"],
                  "metrics": {"a": {"psi": 5.0}, "b": {"psi": 1.0}, "c": {"psi": 0.0}}},
        "performance": {"insufficient_data": False, "pr_auc": 0.76},
        "decision": {"drift_detected": True, "performance_judged": True, "retrain_recommended": True,
                     "reasons": ["data drift"]},
    }
    p = tmp_path / "r.json"
    p.write_text(json.dumps(report))
    s = monitor_summary(str(p))
    assert s["available"] and s["retrain_recommended"] and s["pr_auc"] == 0.76
    assert [x["metric"] for x in s["drifted_metrics"]] == ["a", "b"]  # worst first
    report["performance"] = {"insufficient_data": True}
    p.write_text(json.dumps(report))
    assert monitor_summary(str(p))["pr_auc"] is None


def test_monitor_summary_tolerates_missing_or_bad_files(tmp_path):
    assert monitor_summary(str(tmp_path / "nope.json")) == {"available": False}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert monitor_summary(str(bad))["available"] is False
    bad.write_text("{}")
    assert monitor_summary(str(bad))["available"] is False


def test_warning_level_is_50_at_the_threshold_and_monotonic():
    assert warning_level(-0.772, -0.772) == 50.0
    levels = [warning_level(s, -0.772) for s in (-9, -3, -1.5, -0.772, 0, 3, 12)]
    assert levels == sorted(levels) and levels[0] < 1 and levels[-1] > 99
    assert warning_level(1e9, 0.0) == 100.0 and warning_level(-1e9, 0.0) == 0.0  # no overflow


def test_status_calm_watch_alert_warming(client, raw_machine):
    raw = client.get("/model").json()["raw_metrics"]
    predictor = client.app.state.predictor
    thr = predictor.model.threshold
    for name in ("calm", "watch", "alert"):
        for _, row in raw_machine.head(31).iterrows():
            client.post("/ingest", json={"machine": name, "metrics": _tick(row, raw)})
    client.post("/ingest", json={"machine": "new", "metrics": _tick(raw_machine.iloc[0], raw)})
    model = predictor.model

    def score_for(level):  # the score that displays at a given 0-100 level, on this model's own scale
        lo, hi = (0.0, 1.0) if model.name in PROBABILITY_SCORERS else (thr - 100, thr + 100)
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if display_level(mid, model) < level else (lo, mid)
        return lo

    predictor.recent["calm"][-1] = (score_for(5), False)
    predictor.recent["watch"][-1] = (score_for(40), False)  # just under the alert line
    predictor.recent["alert"][-1] = (score_for(90), True)
    by = {m["machine"]: m for m in client.get("/dashboard/data").json()["machines"]}
    assert by["calm"]["status"] == "calm" and by["calm"]["level"] < WATCH_LEVEL
    assert by["watch"]["status"] == "watch" and WATCH_LEVEL <= by["watch"]["level"] < 50
    assert by["alert"]["status"] == "alert" and by["alert"]["level"] > 50
    assert by["new"]["status"] == "warming" and by["new"]["level"] is None and by["new"]["levels"] == []
    assert len(by["alert"]["levels"]) == len(by["alert"]["history"])


def test_page_uses_plain_language(client):
    html = client.get("/dashboard").text
    for phrase in ("Your machines", "Is the early-warning model still reliable?", "How to read this page", "Calm"):
        assert phrase in html


def test_page_script_parses(client, tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "page.js"
    script.write_text(re.search(r"<script>(.*)</script>", client.get("/dashboard").text, re.S).group(1))
    res = subprocess.run([node, "--check", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_service_health_latency_errors_cost_and_confidence(client, raw_machine):
    raw = client.get("/model").json()["raw_metrics"]
    for _, row in raw_machine.head(70).iterrows():
        client.post("/ingest", json={"machine": "a", "metrics": _tick(row, raw)})
    client.post("/ingest", json={"machine": "a", "metrics": {}})  # rejected input -> 422
    d = client.get("/dashboard/data").json()
    s = d["service"]
    assert s["predictions_total"] == 70 and s["predictions_per_min"] >= 70
    assert 0 < s["latency_ms"]["p50"] <= s["latency_ms"]["p95"] and s["latency_ms"]["n"] == 70
    assert s["error_rate_5xx"] == 0 and s["error_rate_4xx"] > 0
    assert s["cost"]["usd_per_million_predictions"] > 0 and s["process"]["rss_mb"] > 0
    c = d["confidence"]
    warmup = client.get("/model").json()["warmup_ticks"]
    assert c["n"] == 70 - warmup + 1 and 0 <= c["clear_share"] <= 1  # one score per tick once warmed up


def test_monitor_summary_exposes_business_kpis_without_nan(tmp_path):
    report = {
        "created_utc": "2026-12-01T00:00:00+00:00", "model": {"name": "logistic", "dataset_id": "abc"},
        "reference_pr_auc": 0.67, "n_predictions": 100,
        "drift": {"drift_share": 0.0, "drifted_metrics": [], "metrics": {}},
        "performance": {"insufficient_data": False, "pr_auc": 0.7, "alert_precision": 0.5, "alert_recall": 0.8,
                        "alert_false_positive_rate": 0.1, "roc_auc": 0.9, "positive_rate": 0.2,
                        "n_incidents": 10, "n_warned": 9, "incident_recall": 0.9, "median_lead_s": float("nan"),
                        "false_alarms_per_machine_hour": 3.0},
        "decision": {"drift_detected": False, "performance_judged": True, "retrain_recommended": False, "reasons": []},
    }
    p = tmp_path / "r.json"
    p.write_text(json.dumps(report))
    s = monitor_summary(str(p))
    assert s["business"]["n_warned"] == 9 and s["business"]["median_lead_s"] is None  # NaN -> None
    assert s["accuracy"]["alert_precision"] == 0.5
    json.dumps(s, allow_nan=False)


def test_page_has_every_monitoring_area(client):
    html = client.get("/dashboard").text
    for phrase in ("Service health", "Business impact", "Prediction latency", "Server errors", "Inference cost",
                   "Tokens", "Confident predictions", "Incidents warned in time", "Signals drifted"):
        assert phrase in html


def test_probability_scores_use_the_same_display_scale():
    from types import SimpleNamespace

    from iew.serve.app import display_level
    lgbm = SimpleNamespace(name="lightgbm", threshold=0.4)
    assert display_level(0.4, lgbm) == 50.0  # at the threshold
    assert display_level(0.02, lgbm) < 20 and display_level(0.95, lgbm) > 80  # spread out, not squashed near 50
    logistic = SimpleNamespace(name="logistic", threshold=-0.77)
    assert display_level(-0.77, logistic) == 50.0 and display_level(5.0, logistic) == warning_level(5.0, -0.77)
