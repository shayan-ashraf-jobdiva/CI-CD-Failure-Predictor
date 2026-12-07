#!/usr/bin/env python
"""End-to-end MLOps feedback loop on recorded data, in a sandbox (never touches models/champion.joblib).

    New data arrives -> live API scores it -> monitor detects drift / degraded performance
      -> retrain challenger -> champion-challenger comparison on a held-out split
      -> promote (archive old, update registry alias) or reject -> hot-reload the API

    python scripts/drift_demo.py --new-raw-dir data/raw/sim_v2
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import requests  # noqa: E402
import yaml  # noqa: E402

from iew.mlops.monitor import print_report, run_monitor  # noqa: E402
from iew.mlops.retrain import print_decision, retrain  # noqa: E402

API = "http://127.0.0.1:8123"
TOKEN = "demo-token"


def replay(raw_dir: Path, raw_metrics: list[str], pred_offset: float, max_ticks: int | None, outcomes_path: Path) -> int:
    """Stream recorded ticks through the live API in lock-step across machines; log outcomes alongside."""
    meta = json.loads((raw_dir / "meta.json").read_text())
    frames = {m: pd.read_csv(raw_dir / f"{m}.csv") for m in meta["machines"]}
    n = min(len(f) for f in frames.values())
    n = min(n, max_ticks) if max_ticks else n
    sess = requests.Session()
    sent = 0
    with open(outcomes_path, "a", encoding="utf-8") as out:
        for i in range(n):
            ts = pred_offset + i
            for machine, df in frames.items():
                row = df.iloc[i]
                sess.post(f"{API}/ingest", json={"machine": machine, "timestamp": ts, "metrics": {k: float(row[k]) for k in raw_metrics}}, timeout=10)
                out.write(json.dumps({"ts": ts, "machine": machine, "slo_violation": int(row["slo_violation"])}) + "\n")
                sent += 1
    return sent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-raw-dir", required=True)
    ap.add_argument("--workdir", default="logs/demo")
    ap.add_argument("--margin", type=float, default=0.02)
    args = ap.parse_args()

    work = Path(args.workdir)
    shutil.rmtree(work, ignore_errors=True)
    models = work / "models"
    models.mkdir(parents=True)
    for name in ("champion.joblib", "champion.json"):
        shutil.copyfile(ROOT / "models" / name, models / name)
    champ_meta = json.loads((models / "champion.json").read_text())
    ref_dataset = ROOT / "data" / "processed" / champ_meta["dataset_id"]
    pred_log, outcomes = work / "predictions.jsonl", work / "outcomes.jsonl"

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "MODEL_PATH": str(models / "champion.joblib"),
           "PRED_LOG_PATH": str(pred_log), "ADMIN_TOKEN": TOKEN}
    smoothing = ROOT / "configs" / "smoothing.yaml"
    if smoothing.exists():
        s = yaml.safe_load(smoothing.read_text())
        env |= {"ALERT_K": str(s["k"]), "ALERT_N": str(s["n"]), "ALERT_COOLDOWN": str(s["cooldown"])}
    api = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "uvicorn", "--factory", "iew.serve.app:create_app",
                            "--port", "8123", "--log-level", "warning"], env=env)
    try:
        for _ in range(60):
            try:
                if requests.get(f"{API}/health", timeout=1).status_code == 200:
                    break
            except Exception:
                time.sleep(0.5)
        info = requests.get(f"{API}/model").json()
        print(f"API up: model {info['name']} trained on {info['dataset_id']}, smoothing {info['smoothing']}")

        print(f"\n== 1. production traffic: replaying new data from {args.new_raw_dir}")
        n = replay(Path(args.new_raw_dir), info["raw_metrics"], 1_000_000, None, outcomes)
        print(f"   {n} ticks scored")

        print("\n== 2. monitoring")
        rep = run_monitor(ref_dataset, models / "champion.joblib", pred_log, outcomes, reference_pr_auc=champ_meta["test_metrics"]["pr_auc"])
        print_report(rep)
        (work / "monitor-report.json").write_text(json.dumps(rep, indent=2, default=float))

        if not rep["decision"]["retrain_recommended"]:
            print("\nNo retraining needed.")
            return
        print("\n== 3. retraining + champion-challenger")
        decision = retrain(args.new_raw_dir, champion_path=models / "champion.joblib", models_dir=models,
                           previous_dataset=ref_dataset, tracking_uri=f"sqlite:///{work / 'mlflow.db'}", margin=args.margin)
        print_decision(decision)

        if decision["decision"] == "promote":
            print("\n== 4. redeploy: hot-reload the API")
            r = requests.post(f"{API}/admin/reload", headers={"X-Admin-Token": TOKEN}, timeout=30).json()
            print(f"   {r['previous']['dataset_id']} -> {r['current']['dataset_id']}  (kept machine history: {r['kept_machine_history']})")
            n2 = replay(Path(args.new_raw_dir), info["raw_metrics"], 2_000_000, 120, outcomes)
            last = [json.loads(l) for l in pred_log.read_text().splitlines()][-1]
            print(f"   {n2} more ticks scored by the new model (log shows dataset_id {last['dataset_id']})")
        else:
            print("\n== 4. champion kept; API unchanged")
    finally:
        api.terminate()
        api.wait(timeout=10)


if __name__ == "__main__":
    main()
