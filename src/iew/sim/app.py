"""Instrumented demo "shop" service with Prometheus metrics and runtime fault injection.

Endpoints
    GET  /search, /checkout   user-facing routes (CPU work + DB pool query [+ downstream call])
    GET  /health              liveness
    GET  /metrics             Prometheus exposition
    POST /admin/fault         {"kind": ..., "ramp_s": ..., "hold_s": ...}   start a fault now
    POST /admin/clear         stop the active fault
    GET  /admin/state         active fault and its current intensity (ground truth; NOT in /metrics)

The user-visible SLO is defined on the service's own traffic: p95 latency over the last 10 s must be
below 0.5 s and the error ratio below 5%. ``shop_slo_violation`` is 1 while either is broken. The
SLO gauges define the incident *label*; they are not used as prediction features.

Run:  python -m iew.sim.app --port 9101 [--cpu 0]
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import random
import threading
import time
from collections import deque

import psutil
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from .faults import ABRUPT_KIND, ALL_KINDS, FaultSpec

SLO_P95_S = 0.5
SLO_ERROR_RATIO = 0.05
SLO_WINDOW_S = 10.0
SLO_MIN_SAMPLES = 20

LEAK_MAX_BYTES = 200 * 1024 * 1024
LEAK_CHUNK = 4 * 1024 * 1024
LEAK_THRASH_START = 0.6  # fraction of the leak limit where the service starts to thrash
LEAK_THRASH_MAX_S = 1.5
DB_EXTRA_MAX_S = 0.35
EXTERNAL_EXTRA_MAX_S = 0.90
ERROR_PROB_MAX = 0.6
N_HOGS = 4  # CPU-hog threads; at full intensity all four compete with the request loop for the core
HOG_BUFFER = bytes(256 * 1024)
REQUEST_CPU_S = 0.009  # CPU cost of handling one request
# The hogs produce real CPU/event-loop-lag signatures, but the OS keeps the mostly idle request loop
# responsive, so user-facing starvation is MODELLED: above this hog level requests queue for CPU.
CPU_THRASH_START = 0.5
CPU_THRASH_MAX_S = 1.2
POOL_SIZE = 8


def _spin(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


class Service:
    def __init__(self, pool_size: int = POOL_SIZE, seed: int | None = None):
        self.rng = random.Random(seed)
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)
        self.fault: FaultSpec | None = None
        self.fault_t0 = 0.0
        self.leak: list[bytearray] = []
        self.cpu_level = 0.0
        self.pool = asyncio.Semaphore(pool_size)
        self.pool_in_use = 0
        self.pool_waiting = 0
        self.inflight = 0
        self.loop_lag_max = 0.0
        self.window: deque[tuple[float, float, bool]] = deque()
        self._stop = threading.Event()
        self._hogs = [threading.Thread(target=self._hog_loop, args=(k,), daemon=True) for k in range(N_HOGS)]

        self.registry = CollectorRegistry()
        r = self.registry
        self.m_requests = Counter("shop_requests_total", "Requests", ["route", "status"], registry=r)
        self.m_latency = Histogram(
            "shop_request_duration_seconds", "Latency", buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5), registry=r
        )
        self.g_inflight = Gauge("shop_inflight_requests", "In-flight requests", registry=r)
        self.g_pool_use = Gauge("shop_db_pool_in_use", "DB pool connections in use", registry=r)
        self.g_pool_wait = Gauge("shop_db_pool_waiting", "Requests waiting for a DB connection", registry=r)
        self.g_lag = Gauge("shop_event_loop_lag_seconds", "Max event-loop lag since last scrape", registry=r)
        self.g_cpu = Gauge("shop_process_cpu_percent", "Process CPU percent", registry=r)
        self.g_rss = Gauge("shop_process_rss_bytes", "Process resident memory", registry=r)
        self.g_threads = Gauge("shop_process_threads", "Process threads", registry=r)
        self.g_fds = Gauge("shop_process_open_fds", "Open file descriptors", registry=r)
        self.g_slo_p95 = Gauge("shop_slo_p95_seconds", "p95 latency over the SLO window", registry=r)
        self.g_slo_err = Gauge("shop_slo_error_ratio", "Error ratio over the SLO window", registry=r)
        self.g_slo_bad = Gauge("shop_slo_violation", "1 while the SLO is violated", registry=r)

    # ---------------------------------------------------------------- fault control
    def start_fault(self, spec: FaultSpec) -> None:
        self.fault = spec
        self.fault_t0 = time.monotonic()

    def clear_fault(self) -> None:
        self.fault = None
        self.cpu_level = 0.0
        self.leak.clear()

    def intensity(self) -> float:
        if self.fault is None:
            return 0.0
        return self.fault.intensity(time.monotonic() - self.fault_t0)

    def _active(self, kind: str) -> float:
        return self.intensity() if self.fault is not None and self.fault.kind == kind else 0.0

    def _hog_loop(self, k: int) -> None:
        """CPU hog. hashlib releases the GIL on large buffers, so hogs compete with the request loop
        for the (pinned) core at the OS level, a real resource-contention effect, not a sleep."""
        while not self._stop.is_set():
            if self.cpu_level * N_HOGS > k:
                hashlib.sha256(HOG_BUFFER).digest()
            else:
                time.sleep(0.05)

    async def fault_driver(self) -> None:
        while True:
            await asyncio.sleep(0.2)
            if self.fault is not None and time.monotonic() - self.fault_t0 >= self.fault.ramp_s + self.fault.hold_s:
                self.clear_fault()
            self.cpu_level = self._active("cpu_saturation")
            target = int(LEAK_MAX_BYTES * self._active("memory_leak") / LEAK_CHUNK)
            while len(self.leak) < target:
                chunk = bytearray(LEAK_CHUNK)
                chunk[::4096] = b"\x01" * (LEAK_CHUNK // 4096)  # touch every page so it is really resident
                self.leak.append(chunk)

    async def lag_monitor(self) -> None:
        while True:
            t = time.perf_counter()
            await asyncio.sleep(0.05)
            self.loop_lag_max = max(self.loop_lag_max, time.perf_counter() - t - 0.05)

    # ---------------------------------------------------------------- request handling
    async def _db_query(self) -> None:
        self.pool_waiting += 1
        async with self.pool:
            self.pool_waiting -= 1
            self.pool_in_use += 1
            try:
                q = 0.010 + DB_EXTRA_MAX_S * self._active("db_contention")
                await asyncio.sleep(q * self.rng.uniform(0.8, 1.2))
            finally:
                self.pool_in_use -= 1

    async def handle(self, route: str) -> dict:
        t0 = time.perf_counter()
        status = 200
        self.inflight += 1
        try:
            if self.fault is not None and self.fault.kind == ABRUPT_KIND and self.intensity() > 0 and route == "checkout":
                await asyncio.sleep(0.005)
                raise HTTPException(503, "dependency unavailable")
            if self.rng.random() < ERROR_PROB_MAX * self._active("error_burst"):
                await asyncio.sleep(0.005)
                raise HTTPException(500, "internal error")
            _spin(REQUEST_CPU_S)
            await self._db_query()
            if route == "checkout":
                await asyncio.sleep(self.rng.uniform(0.02, 0.04) + EXTERNAL_EXTRA_MAX_S * self._active("latency_creep"))
            if self.cpu_level > CPU_THRASH_START:
                await asyncio.sleep(CPU_THRASH_MAX_S * (self.cpu_level - CPU_THRASH_START) / (1 - CPU_THRASH_START))
            leak_frac = len(self.leak) * LEAK_CHUNK / LEAK_MAX_BYTES
            if leak_frac > LEAK_THRASH_START:
                await asyncio.sleep(LEAK_THRASH_MAX_S * (leak_frac - LEAK_THRASH_START) / (1 - LEAK_THRASH_START))
            return {"ok": True}
        except HTTPException as exc:
            status = exc.status_code
            raise
        finally:
            self.inflight -= 1
            dt = time.perf_counter() - t0
            self.m_requests.labels(route=route, status=str(status)).inc()
            self.m_latency.observe(dt)
            self.window.append((time.monotonic(), dt, status < 500))

    # ---------------------------------------------------------------- metrics
    def slo_state(self) -> tuple[float, float, int]:
        cutoff = time.monotonic() - SLO_WINDOW_S
        while self.window and self.window[0][0] < cutoff:
            self.window.popleft()
        n = len(self.window)
        if n < SLO_MIN_SAMPLES:
            return 0.0, 0.0, 0
        lat = sorted(x[1] for x in self.window)
        p95 = lat[min(int(0.95 * n), n - 1)]
        err = sum(1 for x in self.window if not x[2]) / n
        return p95, err, int(p95 > SLO_P95_S or err > SLO_ERROR_RATIO)

    def render_metrics(self) -> bytes:
        self.g_inflight.set(self.inflight)
        self.g_pool_use.set(self.pool_in_use)
        self.g_pool_wait.set(self.pool_waiting)
        self.g_lag.set(self.loop_lag_max)
        self.loop_lag_max = 0.0
        self.g_cpu.set(self.proc.cpu_percent(None))
        self.g_rss.set(self.proc.memory_info().rss)
        self.g_threads.set(self.proc.num_threads())
        # num_fds() is POSIX only; on Windows the equivalent is the handle count
        count_fds = getattr(self.proc, "num_fds", None) or self.proc.num_handles
        self.g_fds.set(count_fds())
        p95, err, bad = self.slo_state()
        self.g_slo_p95.set(p95)
        self.g_slo_err.set(err)
        self.g_slo_bad.set(bad)
        return generate_latest(self.registry)

    def shutdown(self) -> None:
        self._stop.set()


def create_app(seed: int | None = None, background: bool = True) -> FastAPI:
    app = FastAPI(title="iew demo shop", docs_url=None, redoc_url=None)
    holder: dict[str, Service] = {}

    @app.on_event("startup")
    async def _startup() -> None:
        svc = Service(seed=seed)
        holder["svc"] = svc
        if background:
            for hog in svc._hogs:
                hog.start()
            app.state.tasks = [asyncio.create_task(svc.fault_driver()), asyncio.create_task(svc.lag_monitor())]
        app.state.svc = svc

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        for task in getattr(app.state, "tasks", []):
            task.cancel()
        holder["svc"].shutdown()

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/search")
    async def search() -> dict:
        return await holder["svc"].handle("search")

    @app.get("/checkout")
    async def checkout() -> dict:
        return await holder["svc"].handle("checkout")

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(holder["svc"].render_metrics(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/admin/fault")
    async def admin_fault(body: dict = Body(...)) -> dict:
        try:
            spec = FaultSpec(str(body["kind"]), 0.0, float(body.get("ramp_s", 0.0)), float(body["hold_s"]))
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(422, f"invalid fault: {exc}; kinds: {ALL_KINDS}") from exc
        holder["svc"].start_fault(spec)
        return {"started": spec.to_dict()}

    @app.post("/admin/clear")
    async def admin_clear() -> dict:
        holder["svc"].clear_fault()
        return {"cleared": True}

    @app.get("/admin/state")
    async def admin_state() -> JSONResponse:
        svc = holder["svc"]
        return JSONResponse(
            {"fault": svc.fault.to_dict() if svc.fault else None, "intensity": svc.intensity(),
             "leak_mb": len(svc.leak) * LEAK_CHUNK / 1024 / 1024}
        )

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Instrumented demo service")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9101)
    ap.add_argument("--cpu", type=int, default=None, help="pin the process to this CPU core")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    if args.cpu is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {args.cpu})
    uvicorn.run(create_app(seed=args.seed), host=args.host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
