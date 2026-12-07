#!/usr/bin/env python
"""Quality gate + promotion. Exit code 1 when the gate fails (so CI stops before deploying).

    python scripts/model_gate.py --summary models/summary-<id>.json --promote
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iew.models.gate import evaluate_gate, load_gate_config, promote  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=None, help="summary JSON from iew.models.train (default: newest in models/)")
    ap.add_argument("--config", default="configs/gate.yaml")
    ap.add_argument("--promote", action="store_true", help="copy the bundle to models/champion.joblib if the gate passes")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--tracking-uri", default=None, help="also move the MLflow alias 'champion'")
    args = ap.parse_args()

    summary_path = Path(args.summary) if args.summary else max(Path(args.models_dir).glob("summary-*.json"), key=lambda p: p.stat().st_mtime)
    summary = json.loads(summary_path.read_text())
    checks = evaluate_gate(summary, load_gate_config(args.config))
    print(f"Gate for {summary['champion']} on dataset {summary['dataset_id']} ({summary_path.name})")
    for c in checks:
        print("  " + c.line())
    if not all(c.passed for c in checks):
        print("GATE FAILED: model not promoted")
        return 1
    print("GATE PASSED")
    if args.promote:
        dest = promote(summary, checks, args.models_dir, args.tracking_uri)
        print(f"Promoted -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
