"""Put the project back into its demo starting state: the logistic champion, no leftover retrain history.

    python scripts/reset_demo.py

Why: the autopilot replaces models/champion.joblib. After a rehearsal the app serves whatever it promoted last
(for example LightGBM trained on the very recording the demo replays, which makes live numbers look too good).
This rebuilds the dataset from data/raw/sim, retrains the four models, runs the quality gate and promotes the
winner, then clears logs and retrain history so the next `start.bat` shows a fresh automatic deployment.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = os.environ | {"PYTHONPATH": str(ROOT / "src"), "MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "true"}


def step(title: str, *cmd: str) -> None:
    print(f"\n== {title}")
    if subprocess.run([sys.executable, *cmd], cwd=ROOT, env=ENV).returncode:
        raise SystemExit(f"Step failed: {title}")


def clear_derived() -> None:
    """Delete everything the pipeline derives (datasets, models, logs); recordings in data/raw are never touched.

    Needed because train/gate use the NEWEST dataset and summary: a dataset left behind by an automatic retrain
    would otherwise win over the original one.
    """
    shutil.rmtree(ROOT / "data" / "processed", ignore_errors=True)
    for d in ("logs", "models/decisions", "models/archive", "models/backup", "models/challengers"):
        shutil.rmtree(ROOT / d, ignore_errors=True)
    for f in (ROOT / "models").glob("*"):
        if f.is_file() and f.name != ".gitkeep":
            f.unlink()


def main() -> int:
    clear_derived()
    step("1/3 build the dataset from data/raw/sim", "-m", "iew.data.build", "--config", "configs/sim.yaml")
    step("2/3 train and compare the four models", "-m", "iew.models.train")
    step("3/3 quality gate and promote", "scripts/model_gate.py", "--promote")
    for d in ("models/decisions", "models/archive", "models/backup", "logs"):
        shutil.rmtree(ROOT / d, ignore_errors=True)  # training/gating wrote nothing there; keep the state clean
    print("\nDone. models/champion.joblib is the gated winner again; logs and retrain history are cleared.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
