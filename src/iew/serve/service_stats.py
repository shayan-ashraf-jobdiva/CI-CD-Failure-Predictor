"""In-process service monitoring for the dashboard: latency, throughput, errors, the API's own resource use
and an inference cost estimate. Prometheus (``/metrics``) carries the same signals for Grafana; this module
keeps a short rolling window so the dashboard can show them without a Prometheus server."""
from __future__ import annotations

import os
import threading
import time
from collections import deque

import numpy as np

PREDICT_PATHS = {"/ingest", "/predict/batch"}
WINDOW = 2000  # most recent requests kept
DEFAULT_VCPU_HOUR_USD = 0.04  # on-demand price of one vCPU-hour; override with COST_PER_VCPU_HOUR


class ServiceStats:
    def __init__(self) -> None:
        self.started = time.time()
        self.requests: deque = deque(maxlen=WINDOW)  # (time, path, status)
        self.latencies: deque = deque(maxlen=WINDOW)  # seconds, prediction endpoints only
        self.total_requests = 0
        self.total_predictions = 0
        self.lock = threading.Lock()
        try:
            import psutil
            self._proc = psutil.Process()
            self._proc.cpu_percent(None)  # prime: the first call always returns 0
        except Exception:  # psutil missing or unsupported: resource tiles show n/a
            self._proc = None

    def record(self, path: str, status: int, seconds: float) -> None:
        with self.lock:
            self.requests.append((time.time(), path, status))
            self.total_requests += 1
            if path in PREDICT_PATHS and status < 400:
                self.latencies.append(seconds)
                self.total_predictions += 1

    def snapshot(self) -> dict:
        now = time.time()
        with self.lock:
            reqs, lats = list(self.requests), np.array(self.latencies, dtype=float)
            total_req, total_pred = self.total_requests, self.total_predictions
        recent = [r for r in reqs if now - r[0] <= 60]
        pred_recent = sum(1 for r in recent if r[1] in PREDICT_PATHS)
        n = len(reqs)
        e5 = sum(1 for r in reqs if r[2] >= 500)
        e4 = sum(1 for r in reqs if 400 <= r[2] < 500)
        price = float(os.environ.get("COST_PER_VCPU_HOUR", DEFAULT_VCPU_HOUR_USD))
        mean_s = float(lats.mean()) if len(lats) else None
        out = {
            "uptime_s": round(now - self.started),
            "requests_total": total_req, "predictions_total": total_pred,
            "requests_per_min": len(recent), "predictions_per_min": pred_recent,
            "latency_ms": None if not len(lats) else {
                "p50": float(np.percentile(lats, 50) * 1000), "p95": float(np.percentile(lats, 95) * 1000),
                "max": float(lats.max() * 1000), "n": int(len(lats))},
            "error_rate_5xx": e5 / n if n else None, "error_rate_4xx": e4 / n if n else None, "window_requests": n,
            # Inference cost: CPU-seconds actually spent per prediction (its latency, an upper bound) priced per vCPU-hour.
            "cost": {"usd_per_vcpu_hour": price,
                     "usd_per_million_predictions": None if mean_s is None else mean_s * 1e6 / 3600 * price,
                     "usd_so_far": None if mean_s is None else mean_s * total_pred / 3600 * price},
            "process": None,
        }
        if self._proc is not None:
            try:
                out["process"] = {"cpu_pct": self._proc.cpu_percent(None),
                                  "rss_mb": self._proc.memory_info().rss / 2**20,
                                  "threads": self._proc.num_threads()}
            except Exception:
                pass
        return out
