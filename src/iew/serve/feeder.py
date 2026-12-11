"""Bridge for live demos: scrape running shop services once per tick and stream them to the API.

    python -m iew.serve.feeder --api http://api:8000 --shops svc-1=http://shop-1:9101 svc-2=http://shop-2:9101

The machine names must match the ones the model was trained on (svc-1, svc-2, ...), because the
model normalises each machine against its own reference statistics. Unknown names fall back to
pooled statistics, which is fine for a smoke test but less accurate.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import aiohttp

from ..sim.collector import RateTracker, _scrape


async def run_feeder(api: str, shops: dict[str, str], tick_s: float = 1.0, duration_s: float = 0.0, log=print,
                     outcome_log: str | None = None) -> None:
    timeout = aiohttp.ClientTimeout(total=2)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for _ in range(60):  # wait for the API to come up
            try:
                async with session.get(api + "/model") as r:
                    if r.status == 200:
                        info = await r.json()
                        break
            except Exception:
                pass
            await asyncio.sleep(1)
        else:
            raise RuntimeError("API did not become ready")
        raw = info["raw_metrics"]
        log(f"feeding {list(shops)} -> {api} (model {info['name']}, warm-up {info['warmup_ticks']} ticks)")

        trackers = {m: RateTracker() for m in shops}
        for m, url in shops.items():
            trackers[m].update(await _scrape(session, url))
        alerting: dict[str, bool] = {}
        outcomes = open(outcome_log, "a", encoding="utf-8") if outcome_log else None
        t0 = time.monotonic()
        i = 0
        while duration_s <= 0 or time.monotonic() - t0 < duration_s:
            i += 1
            await asyncio.sleep(max(0.0, t0 + i * tick_s - time.monotonic()))
            for machine, url in shops.items():
                try:
                    row = trackers[machine].update(await _scrape(session, url))
                    now = time.time()
                    if outcomes:  # ground truth for later performance monitoring: is the SLO violated right now?
                        outcomes.write(json.dumps({"ts": now, "machine": machine, "slo_violation": int(row["slo_violation"]),
                                                    "metrics": {k: float(row[k]) for k in raw}}) + "\n")
                        outcomes.flush()
                    payload = {"machine": machine, "timestamp": now,
                               "metrics": {k: float(row[k]) for k in raw}}
                    async with session.post(api + "/ingest", json=payload) as r:
                        out = await r.json()
                except Exception as exc:
                    log(f"{machine}: tick failed ({type(exc).__name__}: {exc})")
                    continue
                if out.get("status") == "ok" and out["alert"] != alerting.get(machine):
                    alerting[machine] = out["alert"]
                    log(f"t+{time.monotonic() - t0:5.0f}s {machine}: {'ALERT' if out['alert'] else 'clear'} (risk {out['risk_score']:.2f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--shops", nargs="+", required=True, help="machine=url pairs")
    ap.add_argument("--tick", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--outcome-log", default=None, help="append the observed SLO state per tick (JSONL) for monitoring")
    args = ap.parse_args()
    shops = dict(s.split("=", 1) for s in args.shops)
    try:
        asyncio.run(run_feeder(args.api, shops, args.tick, args.duration, outcome_log=args.outcome_log))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
