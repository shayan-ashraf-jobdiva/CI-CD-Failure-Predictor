"""Production monitoring: data drift, live model performance, and the retrain decision.

Inputs
    reference   raw metrics the model was trained on (from the dataset's reference + train splits)
    pred log    JSONL written by the API: ts, machine, risk_score, alert, metrics, ...
    outcomes    JSONL written by the feeder: ts, machine, slo_violation (the ground truth that arrives later)

Outputs
    drift       per-metric PSI (population stability index) and KS test, plus the share of drifted metrics
    performance PR-AUC / precision / recall / false-positive rate of the live predictions, once the true
                outcome is known. A tick's label needs ``horizon`` more ticks of outcomes, so the newest
                ``horizon`` ticks per machine are left out (same purge rule as training).
    decision    retrain recommended when drift or degraded performance is detected

    python -m iew.mlops.monitor --dataset data/processed/<id> --bundle models/champion.joblib \\
        --pred-log logs/predictions.jsonl --outcomes logs/outcomes.jsonl
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ..data.build import load_manifest, load_split
from ..data.labels import make_horizon_labels
from ..data.sim import close_gaps
from ..models.bundle import IncidentModel
from ..models.metrics import evaluate

PSI_EPS = 1e-4
CONSTANT_SHIFT_PSI = 5.0  # a metric that was constant in training but now varies counts as a large shift


@dataclass(frozen=True)
class Policy:
    psi_threshold: float = 0.2        # conventional "significant shift" level
    ks_alpha: float = 0.01
    drift_share_threshold: float = 0.3  # share of metrics that must drift to call dataset-level drift
    min_rows: int = 200               # below this we refuse to judge drift
    min_positives: int = 30           # below this we refuse to judge performance
    min_pr_auc_ratio: float = 0.7     # live PR-AUC must keep this share of the PR-AUC at promotion time
    min_ratio_to_base_rate: float = 2.0
    close_gap: int = 3
    min_incident_len: int = 3


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index with reference-decile bins. <0.1 stable, 0.1-0.2 moderate, >0.2 large."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant reference metric
        return 0.0 if np.mean(cur == ref[0]) >= 0.99 else CONSTANT_SHIFT_PSI
    edges[0], edges[-1] = -np.inf, np.inf
    ref_p = np.clip(np.histogram(ref, edges)[0] / len(ref), PSI_EPS, None)
    cur_p = np.clip(np.histogram(cur, edges)[0] / len(cur), PSI_EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, metrics: list[str], policy: Policy = Policy()) -> dict[str, Any]:
    if len(current) < policy.min_rows:
        return {"insufficient_data": True, "n_current": len(current), "drift_detected": False, "metrics": {},
                "drifted_metrics": [], "drift_share": 0.0}
    per_metric, drifted = {}, []
    for m in metrics:
        ref, cur = reference[m].to_numpy(float), current[m].to_numpy(float)
        p = psi(ref, cur)
        ks = ks_2samp(ref, cur)
        flag = bool(p >= policy.psi_threshold and ks.pvalue < policy.ks_alpha)
        per_metric[m] = {"psi": round(p, 4), "ks_stat": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue),
                         "ref_mean": float(ref.mean()), "cur_mean": float(cur.mean()), "drifted": flag}
        if flag:
            drifted.append(m)
    share = len(drifted) / len(metrics)
    return {"insufficient_data": False, "n_current": len(current), "metrics": per_metric,
            "drifted_metrics": sorted(drifted, key=lambda m: -per_metric[m]["psi"]),
            "drift_share": share, "drift_detected": share >= policy.drift_share_threshold}


def read_jsonl(path: str | Path, since: float | None = None, until: float | None = None) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if (since is None or rec["ts"] >= since) and (until is None or rec["ts"] < until):
                rows.append(rec)
    return rows


def join_logs(preds: list[dict], outcomes: list[dict]) -> pd.DataFrame:
    p = pd.DataFrame(preds)[["ts", "machine", "risk_score", "alert"]]
    o = pd.DataFrame(outcomes)[["ts", "machine", "slo_violation"]]
    return p.merge(o, on=["ts", "machine"], how="inner").sort_values(["machine", "ts"]).reset_index(drop=True)


def performance_report(joined: pd.DataFrame, model: IncidentModel, interval_s: float, policy: Policy = Policy()) -> dict[str, Any]:
    """Live metrics from predictions joined with what actually happened."""
    horizon = model.horizon_min
    frames = []
    for machine, g in joined.groupby("machine", sort=False):
        label = close_gaps(g["slo_violation"].to_numpy(), policy.close_gap)
        lab = make_horizon_labels(label, horizon, policy.min_incident_len)
        part = pd.concat([g.reset_index(drop=True), lab], axis=1)
        part = part.iloc[: max(len(part) - horizon, 0)]  # labels for the newest ticks are not known yet
        frames.append(part[~part["in_incident"]])
    if not frames:
        return {"insufficient_data": True, "n_scored": 0}
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["ts"], unit="s")
    n_pos = int(df["y"].sum())
    out: dict[str, Any] = {"n_scored": len(df), "n_positive": n_pos, "positive_rate": float(df["y"].mean()) if len(df) else float("nan")}
    if n_pos < policy.min_positives or n_pos == len(df):
        return out | {"insufficient_data": True}
    ev = evaluate(df, df["risk_score"].to_numpy(), model.threshold, min_precision=0.5, interval_s=interval_s, stride=1)
    alerts, y = df["alert"].to_numpy(bool), df["y"].to_numpy() == 1
    tp, fp = int((alerts & y).sum()), int((alerts & ~y).sum())
    return out | {
        "insufficient_data": False,
        "pr_auc": ev["pr_auc"], "roc_auc": ev["roc_auc"],
        "n_incidents": int(ev["n_incidents"]),
        "alert_precision": tp / (tp + fp) if tp + fp else float("nan"),
        "alert_recall": tp / int(y.sum()),
        "alert_false_positive_rate": fp / int((~y).sum()),
        # business view: was each incident warned before users were affected, how early, at what false-alarm cost
        "n_warned": int(ev["n_warned"]), "incident_recall": ev["incident_recall"],
        "median_lead_s": ev["median_lead_s"], "false_alarms_per_machine_hour": ev["false_alarms_per_machine_day"] / 24,
    }


def decide(drift: dict, perf: dict, reference_pr_auc: float | None, policy: Policy = Policy()) -> dict[str, Any]:
    reasons: list[str] = []
    degraded = False
    if drift.get("drift_detected"):
        reasons.append(f"data drift: {len(drift['drifted_metrics'])} of {len(drift['metrics'])} metrics shifted "
                       f"({', '.join(drift['drifted_metrics'][:4])}...)")
    if not perf.get("insufficient_data", True):
        floor = max(policy.min_pr_auc_ratio * reference_pr_auc if reference_pr_auc else 0.0,
                    policy.min_ratio_to_base_rate * perf["positive_rate"])
        if perf["pr_auc"] < floor:
            degraded = True
            reasons.append(f"performance degraded: live PR-AUC {perf['pr_auc']:.3f} < required {floor:.3f}")
    return {"drift_detected": bool(drift.get("drift_detected")), "performance_degraded": degraded,
            "performance_judged": not perf.get("insufficient_data", True), "retrain_recommended": bool(reasons), "reasons": reasons}


def run_monitor(dataset_dir: str | Path, bundle_path: str | Path, pred_log: str | Path, outcomes: str | Path,
                *, since: float | None = None, until: float | None = None, policy: Policy = Policy(),
                reference_pr_auc: float | None = None) -> dict[str, Any]:
    model = IncidentModel.load(bundle_path)
    manifest = load_manifest(dataset_dir)
    interval_s = manifest["config"]["data"]["sample_interval_s"]
    raw = [c for c in model.feature_columns if "__" not in c]
    ref = pd.concat([load_split(dataset_dir, s) for s in ("reference", "train")], ignore_index=True)
    preds = read_jsonl(pred_log, since, until)
    cur = pd.DataFrame([r["metrics"] for r in preds]) if preds else pd.DataFrame(columns=raw)
    drift = drift_report(ref, cur, raw, policy)
    perf = (performance_report(join_logs(preds, read_jsonl(outcomes, since, until)), model, interval_s, policy)
            if preds else {"insufficient_data": True, "n_scored": 0})
    if reference_pr_auc is None:
        # same number the gate and the dashboard quote: the held-out TEST PR-AUC recorded at promotion
        # (champion.json next to the bundle); the bundle itself only carries the validation score
        reference_pr_auc = None
        meta_file = Path(bundle_path).with_name("champion.json")
        if meta_file.exists():
            reference_pr_auc = (json.loads(meta_file.read_text(encoding="utf-8")).get("test_metrics") or {}).get("pr_auc")
        if reference_pr_auc is None:
            reference_pr_auc = model.metadata.get("val", {}).get("pr_auc")
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {"name": model.name, "dataset_id": model.dataset_id, "threshold": model.threshold},
        "reference_pr_auc": reference_pr_auc, "n_predictions": len(preds),
        "drift": drift, "performance": perf, "decision": decide(drift, perf, reference_pr_auc, policy),
    }


def print_report(rep: dict) -> None:
    d, p, dec = rep["drift"], rep["performance"], rep["decision"]
    print(f"Monitor: model {rep['model']['name']} (trained on {rep['model']['dataset_id']}), {rep['n_predictions']} live predictions")
    if d.get("insufficient_data"):
        print(f"  drift: not enough data ({d['n_current']} rows)")
    else:
        print(f"  drift: {len(d['drifted_metrics'])}/{len(d['metrics'])} metrics drifted (share {d['drift_share']:.0%})")
        for m in d["drifted_metrics"][:6]:
            x = d["metrics"][m]
            print(f"    {m:<16} PSI {x['psi']:.2f}  mean {x['ref_mean']:.3g} -> {x['cur_mean']:.3g}")
    if p.get("insufficient_data"):
        print(f"  performance: not enough labelled data ({p.get('n_positive', 0)} positives)")
    else:
        print(f"  performance: PR-AUC {p['pr_auc']:.3f} (base rate {p['positive_rate']:.3f}, reference {rep['reference_pr_auc']}), "
              f"alert precision {p['alert_precision']:.2f}, recall {p['alert_recall']:.2f}, FPR {p['alert_false_positive_rate']:.2f}")
    print(f"  decision: {'RETRAIN RECOMMENDED' if dec['retrain_recommended'] else 'no action'}")
    for r in dec["reasons"]:
        print(f"    - {r}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Monitor drift and live performance; recommend retraining.")
    ap.add_argument("--dataset", required=True, help="dataset the serving model was trained on (drift reference)")
    ap.add_argument("--bundle", default="models/champion.joblib")
    ap.add_argument("--pred-log", default="logs/predictions.jsonl")
    ap.add_argument("--outcomes", default="logs/outcomes.jsonl")
    ap.add_argument("--since", type=float, default=None)
    ap.add_argument("--until", type=float, default=None)
    ap.add_argument("--out", default=None, help="write the full JSON report here")
    ap.add_argument("--fail-on-retrain", action="store_true", help="exit code 3 when retraining is recommended")
    args = ap.parse_args()
    rep = run_monitor(args.dataset, args.bundle, args.pred_log, args.outcomes, since=args.since, until=args.until)
    print_report(rep)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2, default=float))
    return 3 if (args.fail_on_retrain and rep["decision"]["retrain_recommended"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
