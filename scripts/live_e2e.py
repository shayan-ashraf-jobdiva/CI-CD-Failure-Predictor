"""Live end-to-end demo: shop service + load + feeder -> running API; inject two faults and compare
the time of the model's alert with the time the SLO actually breaks.

    make serve &            # API on :8000 (needs models/champion.joblib)
    python scripts/live_e2e.py
"""
import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, SRC)
import aiohttp
from iew.serve.feeder import run_feeder
from iew.sim.collector import _scrape
from iew.sim.fleet import _wait_healthy
from iew.sim.loadgen import make_session, run_load

API, SHOP = "http://127.0.0.1:8000", "http://127.0.0.1:9101"
FAULTS = [(80, "memory_leak", 40, 20), (190, "db_contention", 40, 20)]  # (start_s, kind, ramp, hold)
TOTAL = 290


async def main():
    env = {**os.environ, "PYTHONPATH": SRC}
    shop = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "iew.sim.app", "--port", "9101", "--cpu", "0", "--seed", "0"], env=env)
    events, slo, risk = [], [], []
    try:
        async with make_session() as s:
            await _wait_healthy(s, [SHOP])
            stop = asyncio.Event()
            load = asyncio.create_task(run_load([SHOP], 25.0, stop, 0))
            await asyncio.sleep(10)
            t0 = time.monotonic()
            t_log = lambda msg: events.append((time.monotonic() - t0, msg))
            feeder = asyncio.create_task(run_feeder(API, {"svc-1": SHOP}, 1.0, TOTAL, log=lambda m: t_log(m)))

            async def inject():
                for start, kind, ramp, hold in FAULTS:
                    await asyncio.sleep(max(0, t0 + start - time.monotonic()))
                    async with s.post(SHOP + "/admin/fault", json={"kind": kind, "ramp_s": ramp, "hold_s": hold}) as r:
                        r.raise_for_status()
                    t_log(f"--- fault injected: {kind} (ramp {ramp}s)")

            async def monitor():
                while time.monotonic() - t0 < TOTAL:
                    await asyncio.sleep(1)
                    try:
                        m = await _scrape(s, SHOP)
                        slo.append((time.monotonic() - t0, int(m.get("slo_violation", 0))))
                    except Exception:
                        pass

            await asyncio.gather(feeder, inject(), monitor())
            stop.set(); await load
    finally:
        shop.terminate(); shop.wait(timeout=5)
    print("EVENT TIMELINE (seconds since feeding started)")
    for t, m in events:
        print(f"  t={t:5.0f}s  {m}")
    viol = [t for t, v in slo if v]
    starts, prev = [], 0
    for t, v in slo:
        if v and not prev: starts.append(t)
        prev = v
    print("\nSLO violation episodes began at t =", [round(x) for x in starts])

asyncio.run(main())
