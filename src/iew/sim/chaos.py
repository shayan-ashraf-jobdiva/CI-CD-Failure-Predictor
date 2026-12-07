"""Continuously inject randomised faults into running services (used by docker-compose for live demos).

    python -m iew.sim.chaos --targets http://shop-1:9101 http://shop-2:9101 --seed 0 --duration 3600
"""
from __future__ import annotations

import argparse
import asyncio
import time

from .faults import make_schedule
from .fleet import _inject, _wait_healthy
from .loadgen import make_session


async def run_chaos(targets: list[str], seed: int, duration_s: float, ref_s: float) -> None:
    async with make_session() as session:
        await _wait_healthy(session, targets, timeout_s=120.0)
        t0 = time.monotonic()
        await asyncio.gather(
            *[
                _inject(session, url, make_schedule(seed + i, duration_s, ref_s), t0)
                for i, url in enumerate(targets)
            ]
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=3600.0)
    ap.add_argument("--ref", type=float, default=120.0, help="fault-free seconds before the first fault")
    args = ap.parse_args()
    asyncio.run(run_chaos(args.targets, args.seed, args.duration, args.ref))


if __name__ == "__main__":
    main()
