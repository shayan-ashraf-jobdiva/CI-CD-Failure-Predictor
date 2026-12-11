"""Incident early-warning API.

    POST /ingest         one raw metric tick for a machine; returns the risk score once its history is long enough
    POST /predict/batch  score already-computed feature rows (offline / debugging)
    GET  /model          loaded model metadata and the exact input contract
    GET  /dashboard      live read-only dashboard (machines, model, monitor verdict, model swaps)
    GET  /health         200 when a model is loaded, 503 otherwise
    GET  /metrics        Prometheus metrics (latency, alert counts, per-machine risk, errors)

Streaming design: the service keeps a short per-machine history and builds the *same* causal
rolling-window features as training (``iew.data.features.build_features``), so there is no
training/serving skew (tests replay recorded data through the API and compare with offline scores).
Every scored tick is appended to a JSONL prediction log, which later stages use to measure live
performance once the true outcome (did an SLO breach follow?) is known.

Run:  MODEL_PATH=models/champion.joblib uvicorn --factory iew.serve.app:create_app --port 8000
"""
from __future__ import annotations

import hmac
import json
import math
import os
import re
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from ..data.features import build_features
from ..models.bundle import IncidentModel
from .dashboard import DASHBOARD_HTML, autopilot_summary, monitor_summary
from .loading import load_model_from_env
from .service_stats import ServiceStats
from .smoothing import AlertSmoother, SmoothingConfig

MAX_MACHINES = 5000
MAX_BATCH = 1000
DASHBOARD_HISTORY = 120  # scores kept per machine for the dashboard sparkline
DASHBOARD_EVENTS = 20
_FEATURE = re.compile(r"^(?P<metric>.+)__(?:mean|std|delta|dev)_(?P<w>\d+)$")


WATCH_LEVEL = 30  # display only: a warning level from here up (below the alert line at 50) is shown as "watch"


def warning_level(score: float, threshold: float, scale: float = 1.5) -> float:
    """Display-only 0-100 gauge: 50 is exactly the alert threshold, higher is closer to/above it.
    It is a squashed distance to the threshold, NOT a probability of an incident."""
    z = max(-30.0, min(30.0, (score - threshold) / scale))
    return round(100.0 / (1.0 + math.exp(-z)), 1)


PROBABILITY_SCORERS = {"lightgbm"}  # scorers that output P(incident) in [0, 1] instead of log-odds


def display_level(score: float, model: IncidentModel) -> float:
    """``warning_level`` on a common scale: probability scores are mapped to log-odds first, so the
    0-100 gauge means the same thing whichever model type is the champion."""
    if model.name in PROBABILITY_SCORERS:
        def logit(p: float) -> float:
            p = min(max(p, 1e-6), 1 - 1e-6)
            return math.log(p / (1 - p))
        return warning_level(logit(score), logit(model.threshold))
    return warning_level(score, model.threshold)


class Tick(BaseModel):
    machine: str = Field(min_length=1, max_length=128)
    timestamp: float | None = Field(default=None, description="unix seconds; echoed to the prediction log")
    metrics: dict[str, float]


class BatchRequest(BaseModel):
    rows: list[dict]


def contract(model: IncidentModel) -> tuple[list[str], tuple[int, ...]]:
    """(raw metric names in order, rolling windows) implied by the bundle's feature columns."""
    raw, windows = [], set()
    for col in model.feature_columns:
        m = _FEATURE.match(col)
        if m:
            windows.add(int(m["w"]))
        else:
            raw.append(col)
    if not raw or not windows:
        raise ValueError("Model feature columns do not follow the raw/rolling-window convention")
    return raw, tuple(sorted(windows))


class Predictor:
    """Model + per-machine history buffers + prediction log."""

    def __init__(self, model: IncidentModel, source: str, log_path: str | None,
                 smoothing: SmoothingConfig | None = None):
        self.model, self.source = model, source
        self.smoothing = smoothing or SmoothingConfig()
        self.raw, self.windows = contract(model)
        self.needed = max(self.windows) + 1  # rolling(w) needs w rows; delta over w needs w + 1
        self.buffers: dict[str, deque] = {}
        self.smoothers: dict[str, AlertSmoother] = {}
        self.recent: dict[str, deque] = {}  # dashboard only: (score, alert) per machine
        self.events: deque = deque(maxlen=DASHBOARD_EVENTS)
        self.lock = threading.Lock()
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def swap(self, model: IncidentModel, source: str) -> bool:
        """Hot-swap the model. Per-machine history is kept when the input contract is unchanged
        (same raw metrics and windows); alert state is reset because thresholds differ."""
        raw, windows = contract(model)
        with self.lock:
            keep = (raw, windows) == (self.raw, self.windows)
            self.model, self.source = model, source
            self.raw, self.windows = raw, windows
            self.needed = max(windows) + 1
            if not keep:
                self.buffers.clear()
            self.smoothers.clear()
            self.recent.clear()  # scores from the old model are on a different scale
            self.events.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "text": f"model swapped to {model.name} (dataset {model.dataset_id})"})
        return keep

    def snapshot(self) -> dict:
        """Read-only view for the dashboard."""
        with self.lock:
            machines = []
            for name, buf in self.buffers.items():
                rec = list(self.recent.get(name, ()))
                levels = [display_level(r[0], self.model) for r in rec]
                alert = bool(rec[-1][1]) if rec else None
                status = "warming" if not rec else "alert" if alert else "watch" if levels[-1] >= WATCH_LEVEL else "calm"
                machines.append({"machine": name, "buffered": len(buf), "needed": self.needed,
                                 "score": rec[-1][0] if rec else None, "alert": alert, "status": status,
                                 "level": levels[-1] if rec else None, "levels": levels,
                                 "history": [r[0] for r in rec],
                                 "metrics": dict(zip(self.raw, buf[-1])) if buf else {}})
            events = list(self.events)
            levels_all = [display_level(r[0], self.model) for name in self.recent for r in self.recent[name]]
        machines.sort(key=lambda m: (not m["alert"], m["machine"]))
        # Confidence: how decisive recent predictions are. "Clear" = far from the alert line (level < 30 or > 70).
        clear = sum(1 for lv in levels_all if lv < 30 or lv > 70)
        confidence = {"n": len(levels_all), "clear_share": clear / len(levels_all) if levels_all else None,
                      "mean_distance": float(sum(abs(lv - 50) for lv in levels_all) / len(levels_all)) if levels_all else None}
        return {"machines": machines[:48], "events": events, "confidence": confidence}

    def features_for(self, history: list[list[float]]) -> pd.DataFrame:
        feats = build_features(pd.DataFrame(history, columns=self.raw), self.windows)
        return feats.iloc[[-1]][self.model.feature_columns]

    def ingest(self, tick: Tick) -> dict:
        missing = [m for m in self.raw if m not in tick.metrics]
        if missing:
            raise HTTPException(422, f"missing metrics: {missing}")
        values = [tick.metrics[m] for m in self.raw]
        if not all(math.isfinite(v) for v in values):
            raise HTTPException(422, "metrics must be finite numbers (no NaN/inf)")
        with self.lock:
            buf = self.buffers.get(tick.machine)
            if buf is None:
                if len(self.buffers) >= MAX_MACHINES:
                    raise HTTPException(429, f"too many machines (limit {MAX_MACHINES})")
                buf = self.buffers[tick.machine] = deque(maxlen=self.needed)
            buf.append(values)
            history = list(buf)
        out = {"machine": tick.machine, "ticks_buffered": len(history), "ticks_needed": self.needed,
               "model": self.model.name, "model_source": self.source}
        if len(history) < self.needed:
            return out | {"status": "warming_up", "risk_score": None, "alert": None}
        feats = self.features_for(history)
        feats.insert(0, "machine", tick.machine)
        score = float(self.model.score(feats)[0])
        raw_alert = bool(score >= self.model.threshold)
        with self.lock:
            smoother = self.smoothers.get(tick.machine)
            if smoother is None:
                smoother = self.smoothers[tick.machine] = AlertSmoother(self.smoothing)
            alert = smoother.push(raw_alert)
            self.recent.setdefault(tick.machine, deque(maxlen=DASHBOARD_HISTORY)).append((score, alert))
        out |= {"status": "ok", "risk_score": score, "alert": alert, "raw_alert": raw_alert,
                "threshold": self.model.threshold, "horizon_ticks": self.model.horizon_min}
        if self.log_path:
            rec = {"ts": tick.timestamp if tick.timestamp is not None else time.time(), "machine": tick.machine,
                   "risk_score": score, "alert": alert, "raw_alert": raw_alert, "model": self.model.name,
                   "dataset_id": self.model.dataset_id, "metrics": dict(zip(self.raw, values))}
            with self.lock, open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        return out

    def predict_batch(self, rows: list[dict]) -> list[dict]:
        if not rows or len(rows) > MAX_BATCH:
            raise HTTPException(422, f"send between 1 and {MAX_BATCH} rows")
        df = pd.DataFrame(rows)
        if "machine" not in df.columns:
            df["machine"] = "unknown"
        missing = [c for c in self.model.feature_columns if c not in df.columns]
        if missing:
            raise HTTPException(422, f"missing {len(missing)} feature columns, e.g. {missing[:3]}")
        try:
            df[self.model.feature_columns] = df[self.model.feature_columns].astype("float64")
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, f"feature values must be numeric: {exc}") from exc
        if not df[self.model.feature_columns].map(math.isfinite).all().all():
            raise HTTPException(422, "feature values must be finite")
        scores = self.model.score(df)
        return [{"risk_score": float(s), "alert": bool(s >= self.model.threshold)} for s in scores]


def create_app(model: IncidentModel | None = None, source: str = "injected", log_path: str | None = None) -> FastAPI:
    """Build the app. With no ``model``, load one from the environment at startup."""
    registry = CollectorRegistry()
    m_http = Counter("iew_http_requests_total", "HTTP requests", ["path", "status"], registry=registry)
    m_pred = Counter("iew_predictions_total", "Scored ticks", ["alert"], registry=registry)
    m_warm = Counter("iew_warmup_ticks_total", "Ticks accepted while a machine was still warming up", registry=registry)
    m_lat = Histogram("iew_predict_latency_seconds", "Latency of /ingest and /predict/batch", registry=registry,
                      buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1))
    g_risk = Gauge("iew_risk_score", "Latest risk score", ["machine"], registry=registry)
    g_alert = Gauge("iew_alert", "1 while the latest tick alerts", ["machine"], registry=registry)
    g_info = Gauge("iew_model_info", "Loaded model", ["model", "dataset_id", "source"], registry=registry)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.error = None
        app.state.predictor = None
        try:
            mdl, src = (model, source) if model is not None else load_model_from_env()
            app.state.predictor = Predictor(mdl, src, log_path or os.environ.get("PRED_LOG_PATH"),
                                            SmoothingConfig.from_env())
            g_info.labels(model=mdl.name, dataset_id=mdl.dataset_id, source=src).set(1)
        except Exception as exc:  # keep serving /health (503) instead of crashing in a restart loop
            app.state.error = f"{type(exc).__name__}: {exc}"
        yield

    app = FastAPI(title="Incident Early-Warning API", version="0.1.0", lifespan=lifespan)
    stats = ServiceStats()

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        stats.record(request.url.path, response.status_code, time.perf_counter() - t0)
        path = request.url.path if request.url.path in {"/ingest", "/predict/batch", "/model", "/health", "/metrics", "/dashboard", "/dashboard/data"} else "other"
        m_http.labels(path=path, status=str(response.status_code)).inc()
        return response

    def predictor() -> Predictor:
        p = app.state.predictor
        if p is None:
            raise HTTPException(503, f"model not loaded: {app.state.error}")
        return p

    @app.get("/health")
    def health() -> dict:
        p = predictor()
        return {"status": "ok", "model": p.model.name, "source": p.source}

    @app.get("/model")
    def model_info() -> dict:
        p = predictor()
        return {
            "name": p.model.name, "source": p.source, "dataset_id": p.model.dataset_id,
            "threshold": p.model.threshold, "horizon_ticks": p.model.horizon_min,
            "raw_metrics": p.raw, "windows": list(p.windows), "warmup_ticks": p.needed,
            "smoothing": p.smoothing.to_dict(),
            "validation_metrics": {k: v for k, v in p.model.metadata.get("val", {}).items()
                                   if k in ("pr_auc", "roc_auc", "positive_rate")},
        }

    @app.post("/ingest")
    def ingest(tick: Tick) -> dict:
        p = predictor()
        t0 = time.perf_counter()
        out = p.ingest(tick)
        m_lat.observe(time.perf_counter() - t0)
        if out["status"] == "ok":
            m_pred.labels(alert=str(out["alert"]).lower()).inc()
            g_risk.labels(machine=tick.machine).set(out["risk_score"])
            g_alert.labels(machine=tick.machine).set(1.0 if out["alert"] else 0.0)
        else:
            m_warm.inc()
        return out

    @app.post("/predict/batch")
    def predict_batch(req: BatchRequest) -> dict:
        p = predictor()
        t0 = time.perf_counter()
        preds = p.predict_batch(req.rows)
        m_lat.observe(time.perf_counter() - t0)
        for r in preds:
            m_pred.labels(alert=str(r["alert"]).lower()).inc()
        return {"model": p.model.name, "predictions": preds}

    @app.post("/admin/reload")
    def reload_model(x_admin_token: str | None = Header(default=None)) -> dict:
        """Re-load the model from MODEL_PATH / the registry alias without restarting (used after promotion)."""
        expected = os.environ.get("ADMIN_TOKEN")
        if not expected:
            raise HTTPException(403, "reload is disabled: set ADMIN_TOKEN to enable it")
        if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
            raise HTTPException(401, "invalid admin token")
        p = predictor()
        previous = {"name": p.model.name, "dataset_id": p.model.dataset_id, "source": p.source}
        mdl, src = load_model_from_env()
        kept_history = p.swap(mdl, src)
        g_info.clear()
        g_info.labels(model=mdl.name, dataset_id=mdl.dataset_id, source=src).set(1)
        return {"previous": previous, "current": {"name": mdl.name, "dataset_id": mdl.dataset_id, "source": src},
                "kept_machine_history": kept_history}

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(DASHBOARD_HTML)

    @app.get("/dashboard/data")
    def dashboard_data() -> dict:
        p = predictor()
        return {"model": model_info(), "monitor": monitor_summary(), "autopilot": autopilot_summary(),
                "service": stats.snapshot(), **p.snapshot()}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app
