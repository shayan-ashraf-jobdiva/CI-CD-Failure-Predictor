"""Scrape ``/metrics`` once per tick and turn Prometheus counters/gauges into per-second features.

Output columns per tick:
    features   req_rate, err_rate, lat_mean, inflight, db_pool_in_use, db_pool_waiting, loop_lag,
               cpu_pct, rss_mb, threads, open_fds
    SLO        slo_p95, slo_err, slo_violation   (used for the incident label only)
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import aiohttp
from prometheus_client.parser import text_string_to_metric_families

FEATURE_COLUMNS = [
    "req_rate", "err_rate", "lat_mean", "inflight", "db_pool_in_use", "db_pool_waiting",
    "loop_lag", "cpu_pct", "rss_mb", "threads", "open_fds",
]
SLO_COLUMNS = ["slo_p95", "slo_err", "slo_violation"]

_GAUGES = {
    "shop_inflight_requests": "inflight",
    "shop_db_pool_in_use": "db_pool_in_use",
    "shop_db_pool_waiting": "db_pool_waiting",
    "shop_event_loop_lag_seconds": "loop_lag",
    "shop_process_cpu_percent": "cpu_pct",
    "shop_process_threads": "threads",
    "shop_process_open_fds": "open_fds",
    "shop_slo_p95_seconds": "slo_p95",
    "shop_slo_error_ratio": "slo_err",
    "shop_slo_violation": "slo_violation",
}


def parse_metrics(text: str) -> dict[str, float]:
    """Flatten one exposition payload into cumulative totals plus current gauge values."""
    out: dict[str, float] = {"req_total": 0.0, "err_total": 0.0, "lat_sum": 0.0, "lat_count": 0.0}
    for family in text_string_to_metric_families(text):
        for s in family.samples:
            if s.name == "shop_requests_total":
                out["req_total"] += s.value
                if str(s.labels.get("status", "")).startswith("5"):
                    out["err_total"] += s.value
            elif s.name == "shop_request_duration_seconds_sum":
                out["lat_sum"] = s.value
            elif s.name == "shop_request_duration_seconds_count":
                out["lat_count"] = s.value
            elif s.name == "shop_process_rss_bytes":
                out["rss_mb"] = s.value / 1024 / 1024
            elif s.name in _GAUGES:
                out[_GAUGES[s.name]] = s.value
    return out


@dataclass
class RateTracker:
    """Converts cumulative counters into per-tick rates for one target."""

    prev: dict[str, float] | None = None
    last_lat: float = 0.0
    last_row: dict[str, float] = field(default_factory=dict)

    def update(self, cur: dict[str, float]) -> dict[str, float]:
        prev = self.prev or cur
        d_req = max(cur["req_total"] - prev["req_total"], 0.0)
        d_err = max(cur["err_total"] - prev["err_total"], 0.0)
        d_cnt = max(cur["lat_count"] - prev["lat_count"], 0.0)
        d_sum = max(cur["lat_sum"] - prev["lat_sum"], 0.0)
        if d_cnt > 0:
            self.last_lat = d_sum / d_cnt
        self.prev = cur
        row = {"req_rate": d_req, "err_rate": d_err, "lat_mean": self.last_lat}
        for col in FEATURE_COLUMNS + SLO_COLUMNS:
            if col not in row:
                row[col] = cur.get(col, float("nan"))
        self.last_row = row
        return row


async def _scrape(session: aiohttp.ClientSession, base_url: str) -> dict[str, float]:
    async with session.get(base_url + "/metrics", timeout=aiohttp.ClientTimeout(total=0.9)) as resp:
        return parse_metrics(await resp.text())


async def seed_trackers(session: aiohttp.ClientSession, targets: dict[str, str]) -> dict[str, RateTracker]:
    trackers = {m: RateTracker() for m in targets}
    for machine, url in targets.items():
        trackers[machine].update(await _scrape(session, url))
    return trackers


async def collect(
    session: aiohttp.ClientSession,
    targets: dict[str, str],
    trackers: dict[str, RateTracker],
    t0: float,
    n_ticks: int,
    tick_s: float = 1.0,
) -> dict[str, list[dict[str, float]]]:
    """Scrape all targets at absolute deadlines ``t0 + i * tick_s``. A failed scrape yields NaNs."""
    rows: dict[str, list[dict[str, float]]] = {m: [] for m in targets}
    machines = list(targets)
    for i in range(n_ticks):
        delay = t0 + i * tick_s - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        results = await asyncio.gather(*[_scrape(session, targets[m]) for m in machines], return_exceptions=True)
        for machine, res in zip(machines, results):
            if isinstance(res, Exception):
                row = {c: float("nan") for c in FEATURE_COLUMNS + SLO_COLUMNS}
                row["req_rate"] = row["err_rate"] = float("nan")
            else:
                row = trackers[machine].update(res)
            rows[machine].append({"tick": i, **row})
    return rows
