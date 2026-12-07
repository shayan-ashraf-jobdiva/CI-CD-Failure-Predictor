"""Run a small fleet of instrumented services under load with injected faults and record everything.

    python -m iew.sim.fleet --out data/raw/sim --instances 4 --duration 2400 --ref 300
    python -m iew.sim.fleet --out /tmp/probe --probe        # one instance, one fault of each kind

Writes ``<out>/<machine>.csv`` (one row per tick), ``faults.csv`` (ground-truth fault log) and
``meta.json``. Services run as local subprocesses (no Docker needed); the same service and load
generator also run under docker-compose (see deploy/).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import pandas as pd

from .collector import FEATURE_COLUMNS, SLO_COLUMNS, collect, seed_trackers
from .faults import ALL_KINDS, FaultSpec, make_schedule
from .loadgen import make_session, run_load

SRC_DIR = Path(__file__).resolve().parents[2]


PROBE_RAMP_S, PROBE_HOLD_S, PROBE_GAP_S = 30.0, 15.0, 25.0


def probe_schedule(
    ref_s: float,
    ramp_s: float = PROBE_RAMP_S,
    hold_s: float = PROBE_HOLD_S,
    gap_s: float = PROBE_GAP_S,
    kinds: tuple[str, ...] = ALL_KINDS,
) -> list[FaultSpec]:
    specs, t = [], ref_s + gap_s
    for kind in kinds:
        spec = FaultSpec(kind, t, 0.0 if kind == "abrupt_outage" else ramp_s, hold_s)
        specs.append(spec)
        t = spec.end_s + gap_s
    return specs


async def _wait_healthy(session: aiohttp.ClientSession, urls: list[str], timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    pending = set(urls)
    while pending:
        for url in list(pending):
            try:
                async with session.get(url + "/health") as resp:
                    if resp.status == 200:
                        pending.discard(url)
            except Exception:
                pass
        if pending:
            if time.monotonic() > deadline:
                raise RuntimeError(f"services did not become healthy: {sorted(pending)}")
            await asyncio.sleep(0.3)


async def _inject(session: aiohttp.ClientSession, url: str, specs: list[FaultSpec], t0: float) -> None:
    for spec in specs:
        delay = t0 + spec.start_s - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        async with session.post(url + "/admin/fault", json={"kind": spec.kind, "ramp_s": spec.ramp_s, "hold_s": spec.hold_s}) as r:
            r.raise_for_status()


async def run_fleet(
    out_dir: Path,
    *,
    instances: int,
    duration_s: float,
    ref_s: float,
    seed: int,
    base_rps: float,
    probe: bool = False,
    probe_kinds: tuple[str, ...] = ALL_KINDS,
    tick_s: float = 1.0,
    warmup_s: float = 15.0,
    base_port: int = 9101,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    machines = [f"svc-{i + 1}" for i in range(instances)]
    urls = {m: f"http://127.0.0.1:{base_port + i}" for i, m in enumerate(machines)}
    env = {**os.environ, "PYTHONPATH": f"{SRC_DIR}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    n_cpu = os.cpu_count() or 1
    procs = [
        subprocess.Popen(
            [sys.executable, "-m", "iew.sim.app", "--port", str(base_port + i), "--cpu", str(i % n_cpu), "--seed", str(seed + i)],
            env=env,
        )
        for i in range(instances)
    ]
    try:
        schedules = {
            m: (probe_schedule(ref_s, kinds=probe_kinds) if probe else make_schedule(seed + i, duration_s, ref_s))
            for i, m in enumerate(machines)
        }
        stop = asyncio.Event()
        async with make_session() as session:
            await _wait_healthy(session, list(urls.values()))
            load = asyncio.create_task(run_load(list(urls.values()), base_rps, stop, seed))
            print(f"warming up for {warmup_s:.0f}s ...", flush=True)
            await asyncio.sleep(warmup_s)
            trackers = await seed_trackers(session, urls)

            t0 = time.monotonic() + 1.0
            n_ticks = int(duration_s / tick_s)
            injectors = [asyncio.create_task(_inject(session, urls[m], schedules[m], t0)) for m in machines]
            progress = asyncio.create_task(_progress(t0, duration_s))
            rows = await collect(session, urls, trackers, t0, n_ticks, tick_s)
            progress.cancel()
            for task in injectors:
                task.cancel()
            stop.set()
            await load

        for machine in machines:
            pd.DataFrame(rows[machine], columns=["tick"] + FEATURE_COLUMNS + SLO_COLUMNS).to_csv(out_dir / f"{machine}.csv", index=False)
        pd.DataFrame(
            [{"machine": m, **s.to_dict()} for m in machines for s in schedules[m]],
            columns=["machine", "kind", "start_s", "ramp_s", "hold_s", "end_s"],
        ).to_csv(out_dir / "faults.csv", index=False)
        (out_dir / "meta.json").write_text(json.dumps({
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "machines": machines, "tick_s": tick_s, "duration_s": duration_s, "ref_s": ref_s,
            "seed": seed, "base_rps": base_rps, "probe": probe,
            "feature_columns": FEATURE_COLUMNS, "slo_columns": SLO_COLUMNS,
        }, indent=2))
        return out_dir
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


async def _progress(t0: float, duration_s: float) -> None:
    while True:
        await asyncio.sleep(60)
        print(f"  {min(time.monotonic() - t0, duration_s):.0f}/{duration_s:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run an instrumented fleet and record labelled metrics.")
    ap.add_argument("--out", default="data/raw/sim")
    ap.add_argument("--instances", type=int, default=4)
    ap.add_argument("--duration", type=float, default=2400.0, help="seconds of recording")
    ap.add_argument("--ref", type=float, default=300.0, help="fault-free reference seconds at the start")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rps", type=float, default=25.0, help="mean requests/s per instance")
    ap.add_argument("--probe", action="store_true", help="one fault of every kind, for tuning/debugging")
    ap.add_argument("--probe-kinds", nargs="+", default=list(ALL_KINDS), choices=ALL_KINDS)
    args = ap.parse_args()
    if args.probe:
        args.instances = 1
        args.ref = min(args.ref, 30.0)
        args.duration = args.ref + PROBE_GAP_S + len(args.probe_kinds) * (PROBE_RAMP_S + PROBE_HOLD_S + PROBE_GAP_S) + 10
    out = asyncio.run(run_fleet(
        Path(args.out), instances=args.instances, duration_s=args.duration, ref_s=args.ref,
        seed=args.seed, base_rps=args.rps, probe=args.probe, probe_kinds=tuple(args.probe_kinds),
    ))
    print(f"Done. Wrote {out}")


if __name__ == "__main__":
    main()
