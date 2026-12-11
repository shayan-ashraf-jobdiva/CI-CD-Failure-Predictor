"""One-command local stack: API + simulated live traffic + periodic monitoring + dashboard.

    python scripts/start_app.py              # API on :8000, replays data/raw/sim_v2, opens /dashboard
    python scripts/start_app.py --speed 0.5  # slower replay (seconds per tick)

What it does, in order:
  1. checks the champion model and the dataset it was trained on (rebuilds the dataset if missing)
  2. starts the prediction API as a child process (logs in logs/api.log)
  3. replays a recording through POST /ingest, writing the prediction log and an outcome log
  4. every --monitor-every ticks runs the autopilot (iew.mlops.autopilot): monitor -> retrain when drift or a
     performance drop is detected -> hot-deploy the promoted model -> verify (rollback on failure).
     With --no-auto-retrain it only runs the monitor. Both write logs/monitor.json (the dashboard reads it)
  5. keeps the API running after the replay ends; Ctrl+C stops everything

The traffic is a replay of recorded data, not a live service. It stands in for production so the
whole loop can be shown on one machine.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], env: dict, quiet: bool = False) -> int:
    if not quiet:
        return subprocess.run(cmd, cwd=ROOT, env=env).returncode
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if res.returncode:  # show why, instead of failing silently
        print("    " + "\n    ".join((res.stdout + res.stderr).strip().splitlines()[-12:]))
    return res.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--recording", default="data/raw/sim_v2", help="recording directory to replay as traffic")
    ap.add_argument("--speed", type=float, default=0.2, help="seconds between ticks (0 = as fast as possible)")
    ap.add_argument("--monitor-every", type=int, default=300, help="run the monitor every N replayed ticks")
    ap.add_argument("--max-ticks", type=int, default=None, help="stop replaying after N ticks (default: whole recording)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-auto-retrain", action="store_true", help="only monitor; never retrain or redeploy")
    ap.add_argument("--from-live-logs", action="store_true",
                    help="autopilot retrains on the logs of the traffic the API saw, not on the recording file")
    ap.add_argument("--min-live-ticks", type=int, default=1500, help="ticks per machine before a live-log retrain is allowed")
    ap.add_argument("--retrain-cooldown", type=float, default=300, help="minimum seconds between two automatic retrains")
    args = ap.parse_args()

    env = os.environ | {"PYTHONPATH": str(ROOT / "src"), "MODEL_PATH": "models/champion.joblib",
                        "PRED_LOG_PATH": "logs/predictions.jsonl", "MONITOR_REPORT": "logs/monitor.json",
                        "ADMIN_TOKEN": os.environ.get("ADMIN_TOKEN", "demo-token")}
    champion = ROOT / "models" / "champion.joblib"
    if not champion.exists():
        print("No champion model. Run:  python -m iew.models.train   then   python scripts/model_gate.py --promote")
        return 1
    dataset = ROOT / "data" / "processed" / json.loads((ROOT / "models" / "champion.json").read_text())["dataset_id"]
    if not dataset.exists():
        print("Rebuilding the training dataset (needed as the drift reference) ...")
        if run([sys.executable, "-m", "iew.data.build", "--config", "configs/sim.yaml"], env):
            return 1
    rec = ROOT / args.recording
    machines = json.loads((rec / "meta.json").read_text())["machines"]
    frames = {m: pd.read_csv(rec / f"{m}.csv") for m in machines}

    (ROOT / "logs").mkdir(exist_ok=True)
    pred_log, out_log, monitor_json = ROOT / "logs/predictions.jsonl", ROOT / "logs/outcomes.jsonl", ROOT / "logs/monitor.json"
    for f in (pred_log, out_log, monitor_json, ROOT / "logs/autopilot.jsonl"):  # start each session from a clean slate
        f.unlink(missing_ok=True)

    base = f"http://127.0.0.1:{args.port}"
    api_log = open(ROOT / "logs/api.log", "w", encoding="utf-8")
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "--factory", "iew.serve.app:create_app",
                            "--port", str(args.port)], cwd=ROOT, env=env, stdout=api_log, stderr=subprocess.STDOUT)
    try:
        print(f"Starting the API on port {args.port} ...")
        for _ in range(120):
            if api.poll() is not None:
                print("The API exited early. See logs/api.log")
                return 1
            try:
                if requests.get(base + "/health", timeout=1).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            print("The API did not become healthy in 2 minutes. See logs/api.log")
            return 1

        print(f"\n  Dashboard:  {base}/dashboard\n  API docs:   {base}/docs\n  Press Ctrl+C to stop.\n")
        if not args.no_browser:
            webbrowser.open(f"{base}/dashboard")

        metrics = requests.get(base + "/model", timeout=10).json()["raw_metrics"]
        n = min(len(df) for df in frames.values())
        n = min(n, args.max_ticks) if args.max_ticks else n
        monitor_cmd = [sys.executable, "-m", "iew.mlops.monitor", "--dataset", str(dataset), "--bundle", str(champion),
                       "--pred-log", str(pred_log), "--outcomes", str(out_log), "--out", str(monitor_json)]
        pilot_cmd = [sys.executable, "-m", "iew.mlops.autopilot", "--once", "--api", base, "--new-raw-dir", args.recording,
                     "--cooldown", str(args.retrain_cooldown)]
        if args.from_live_logs:
            pilot_cmd += ["--from-live-logs", "--min-live-ticks", str(args.min_live_ticks)]
        pilot, pilot_log = None, ROOT / "logs/autopilot.log"

        def pilot_done() -> None:  # report a finished autopilot cycle (its last line is the one-line summary)
            nonlocal pilot
            if pilot is not None and pilot.poll() is not None:
                lines = pilot_log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
                print(f"  autopilot: {lines[-1] if lines else f'exited with code {pilot.returncode}'}")
                pilot = None

        session = requests.Session()
        with open(out_log, "a", encoding="utf-8") as outcomes:
            for i in range(n):
                for name, df in frames.items():
                    row = df.iloc[i]
                    session.post(base + "/ingest", timeout=10, json={
                        "machine": name, "timestamp": float(i), "metrics": {k: float(row[k]) for k in metrics}})
                    outcomes.write(json.dumps({"ts": float(i), "machine": name, "slo_violation": int(row["slo_violation"]),
                                               "metrics": {k: float(row[k]) for k in metrics}}) + "\n")
                outcomes.flush()
                pilot_done()
                if (i + 1) % args.monitor_every == 0 or i + 1 == n:
                    if args.no_auto_retrain:
                        code = run(monitor_cmd, env, quiet=True)
                        print(f"  tick {i + 1}/{n}: monitor {'updated logs/monitor.json' if code == 0 else f'failed (exit {code})'}")
                    elif pilot is None:  # runs in the background so traffic keeps flowing during a retrain
                        print(f"  tick {i + 1}/{n}: autopilot cycle started (monitor -> retrain if needed -> deploy)")
                        pilot = subprocess.Popen(pilot_cmd, cwd=ROOT, env=env, stdout=open(pilot_log, "w", encoding="utf-8"),
                                                 stderr=subprocess.STDOUT)
                if args.speed:
                    time.sleep(args.speed)
        if pilot is not None:
            pilot.wait()
            pilot_done()
        print("Replay finished. The API stays up; Ctrl+C to stop.")
        if args.max_ticks is None:
            while api.poll() is None:
                time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping ...")
    finally:
        api.terminate()
        try:
            api.wait(timeout=10)
        except subprocess.TimeoutExpired:
            api.kill()
        api_log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
