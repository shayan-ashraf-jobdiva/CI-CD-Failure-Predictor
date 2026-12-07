"""Open-loop traffic generator: Poisson arrivals with a slow sinusoidal ("diurnal") rate swing.

Open-loop means requests keep arriving even when the service slows down, which is how real user
traffic behaves and why queues build up during degradations.

    python -m iew.sim.loadgen --targets http://127.0.0.1:9101 --rps 25 --duration 120
"""
from __future__ import annotations

import argparse
import asyncio
import math
import random
import time

import aiohttp

CHECKOUT_SHARE = 0.3


async def _one(session: aiohttp.ClientSession, url: str) -> None:
    try:
        async with session.get(url) as resp:
            await resp.read()
    except Exception:  # timeouts/refusals are expected during faults; the service-side metrics record impact
        pass


async def target_load(
    session: aiohttp.ClientSession,
    base_url: str,
    base_rps: float,
    stop: asyncio.Event,
    *,
    seed: int = 0,
    period_s: float = 600.0,
    swing: float = 0.4,
    phase: float = 0.0,
) -> None:
    rng = random.Random(seed)
    t0 = time.monotonic()
    pending: set[asyncio.Task] = set()
    while not stop.is_set():
        t = time.monotonic() - t0
        rate = max(1.0, base_rps * (1.0 + swing * math.sin(2 * math.pi * t / period_s + phase)))
        await asyncio.sleep(rng.expovariate(rate))
        route = "/checkout" if rng.random() < CHECKOUT_SHARE else "/search"
        task = asyncio.create_task(_one(session, base_url + route))
        pending.add(task)
        task.add_done_callback(pending.discard)
    if pending:
        await asyncio.wait(pending, timeout=5)


def make_session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=5)
    )


async def run_load(targets: list[str], base_rps: float, stop: asyncio.Event, seed: int = 0) -> None:
    async with make_session() as session:
        await asyncio.gather(
            *[
                target_load(session, url, base_rps, stop, seed=seed + i, phase=i * 1.3)
                for i, url in enumerate(targets)
            ]
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--rps", type=float, default=25.0)
    ap.add_argument("--duration", type=float, default=0.0, help="seconds; 0 = run until interrupted")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    async def _run() -> None:
        stop = asyncio.Event()
        if args.duration > 0:
            asyncio.get_running_loop().call_later(args.duration, stop.set)
        await run_load(args.targets, args.rps, stop, args.seed)

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
