"""Turn what the running API saw into a training recording, so the retrain loop can learn from live data.

The prediction log holds every scored tick with its raw metrics; the outcome log holds whether the
service was actually violating its SLO at that tick. Together they have the same shape as
a fleet recording (``<machine>.csv`` + ``meta.json`` + ``faults.csv``) and can go straight into
``iew.mlops.retrain``.

Limits, stated plainly:
- If the outcome log carries raw metrics (the feeder and start_app write them), every tick is used. Otherwise the
  fallback joins the API's prediction log, which only holds scored ticks, so each machine's first warm-up ticks are
  missing. Rows are renumbered 0..n-1 per machine; a gap in the timestamps is not repaired.
- The per-machine normaliser needs an incident-free reference period. We take the leading rows before the
  machine's first SLO violation (at most ``max_ref_rows``). If there are fewer than ``min_ref_rows`` for any
  machine, we refuse rather than fit the normaliser on incident data.
- The SLO latency/error columns are not in the logs; they are written as 0 (they are never model inputs,
  the label comes from ``slo_violation``).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..sim.collector import SLO_COLUMNS
from .monitor import read_jsonl


def logs_to_recording(pred_log: str | Path, outcomes: str | Path, out_dir: str | Path, *, tick_s: float = 1.0,
                      max_ref_rows: int = 140, min_ref_rows: int = 100) -> dict:
    outs = read_jsonl(outcomes)
    if outs and "metrics" in outs[0]:
        # Preferred: the observation log carries raw metrics for EVERY tick (warm-up included).
        features = list(outs[0]["metrics"])
        df = pd.concat([pd.DataFrame({"ts": [r["ts"] for r in outs], "machine": [r["machine"] for r in outs],
                                      "slo_violation": [int(r["slo_violation"]) for r in outs]}),
                        pd.DataFrame([r["metrics"] for r in outs])[features]], axis=1)
    else:  # fallback: join the API's prediction log (scored ticks only) with plain outcomes
        preds = read_jsonl(pred_log)
        if not preds or not outs:
            raise ValueError("no prediction/outcome logs to learn from yet")
        features = list(preds[0]["metrics"])
        p = pd.DataFrame({"ts": [r["ts"] for r in preds], "machine": [r["machine"] for r in preds]})
        p = pd.concat([p, pd.DataFrame([r["metrics"] for r in preds])[features]], axis=1)
        o = pd.DataFrame({"ts": [r["ts"] for r in outs], "machine": [r["machine"] for r in outs],
                          "slo_violation": [int(r["slo_violation"]) for r in outs]})
        df = p.merge(o.drop_duplicates(["machine", "ts"], keep="last"), on=["machine", "ts"], how="inner")
    if df.empty:
        raise ValueError("no usable observations in the logs yet")
    df = df.drop_duplicates(["machine", "ts"], keep="last").sort_values(["machine", "ts"])

    per_machine = {m: g.reset_index(drop=True) for m, g in df.groupby("machine")}
    ref_rows = []
    for m, g in per_machine.items():
        viol = g.index[g["slo_violation"] > 0]
        ref_rows.append(int(viol[0]) if len(viol) else len(g))
    ref = min(min(ref_rows), max_ref_rows)
    if ref < min_ref_rows:
        raise ValueError(f"no incident-free reference period: need >= {min_ref_rows} leading rows before the first "
                         f"SLO violation on every machine, found {min(ref_rows)}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for m, g in per_machine.items():
        rec = pd.DataFrame({"tick": range(len(g))})
        for c in features:
            rec[c] = g[c].to_numpy()
        rec["slo_p95"], rec["slo_err"], rec["slo_violation"] = 0.0, 0.0, g["slo_violation"].to_numpy()
        rec.to_csv(out / f"{m}.csv", index=False)
    pd.DataFrame(columns=["machine", "kind", "start_s", "ramp_s", "hold_s", "end_s"]).to_csv(out / "faults.csv", index=False)
    n = max(len(g) for g in per_machine.values())
    meta = {"machines": sorted(per_machine), "tick_s": tick_s, "ref_s": float(ref * tick_s), "duration_s": float(n * tick_s),
            "feature_columns": features, "slo_columns": SLO_COLUMNS, "source": "live logs"}
    (out / "meta.json").write_text(json.dumps(meta))
    return {"out_dir": str(out), "machines": len(per_machine), "rows": int(len(df)), "ref_rows": ref}
