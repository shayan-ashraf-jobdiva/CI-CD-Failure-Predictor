#!/usr/bin/env python
"""Smoke test for a running API: contract, warm-up behaviour, errors and (optionally) train/serve parity.

    python scripts/smoke_test.py --api http://localhost:8000 --raw-dir data/raw/sim --bundle models/champion.joblib

With --bundle, recorded ticks are streamed through /ingest and every returned risk score is compared
with the offline score from the same bundle (catches training/serving skew). Exit 1 on any failure.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from iew.data.features import build_features  # noqa: E402
from iew.data.sim import list_machines, load_machine  # noqa: E402
from iew.models.bundle import IncidentModel  # noqa: E402


def check(cond: bool, msg: str, failures: list) -> None:
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--raw-dir", default="data/raw/sim")
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--ticks", type=int, default=150)
    args = ap.parse_args()
    f: list[str] = []

    r = requests.get(args.api + "/health", timeout=10)
    check(r.status_code == 200, f"/health -> {r.status_code}", f)
    info = requests.get(args.api + "/model", timeout=10).json()
    raw, need = info["raw_metrics"], info["warmup_ticks"]
    check(len(raw) > 0 and need > 1, f"/model contract: {len(raw)} metrics, warm-up {need} ticks, threshold {info['threshold']:.3g}", f)

    machine = list_machines(args.raw_dir)[0]
    frame = load_machine(args.raw_dir, machine)
    ticks = frame[raw].head(args.ticks)
    bad = requests.post(args.api + "/ingest", json={"machine": "bad", "metrics": {raw[0]: 1.0}}, timeout=10)
    check(bad.status_code == 422, f"missing metrics rejected -> {bad.status_code}", f)
    # `requests` refuses to serialise NaN, so send it as raw JSON text the way a misbehaving client would
    body = '{"machine": "bad", "metrics": {%s}}' % ", ".join(f'"{k}": {"NaN" if k == raw[0] else "1.0"}' for k in raw)
    nan = requests.post(args.api + "/ingest", data=body, headers={"content-type": "application/json"}, timeout=10)
    check(nan.status_code in (400, 422), f"NaN rejected -> {nan.status_code}", f)

    outs = []
    for _, row in ticks.iterrows():
        resp = requests.post(args.api + "/ingest", json={"machine": machine, "metrics": {k: float(row[k]) for k in raw}}, timeout=10)
        outs.append(resp.json())
    warm = [o for o in outs[: need - 1]]
    check(all(o["status"] == "warming_up" for o in warm), f"first {need - 1} ticks report warming_up", f)
    live = outs[need - 1:]
    check(len(live) > 0 and all(o["status"] == "ok" and o["risk_score"] is not None for o in live), f"{len(live)} later ticks scored", f)

    if args.bundle:
        model = IncidentModel.load(args.bundle)
        feats = build_features(frame.head(args.ticks), info["windows"])
        feats.insert(0, "machine", machine)
        offline = model.score(feats.iloc[need - 1:])
        online = np.array([o["risk_score"] for o in live])
        err = float(np.abs(offline - online).max())
        check(err < 1e-4, f"online == offline scores (max abs diff {err:.2e})", f)

    m = requests.get(args.api + "/metrics", timeout=10).text
    check("iew_predictions_total" in m and "iew_predict_latency_seconds" in m, "/metrics exposes prediction counters and latency", f)
    print("\nSMOKE TEST " + ("FAILED" if f else "PASSED"))
    return 1 if f else 0


if __name__ == "__main__":
    sys.exit(main())
