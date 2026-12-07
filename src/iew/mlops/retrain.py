"""Retrain on new data and decide, by champion-challenger comparison, whether to redeploy.

    New data -> build dataset -> train challenger -> compare with the CURRENT champion on the SAME
    held-out split -> gate -> promote (archive old, update alias, write decision) or reject.

Fairness rules
  * Both models are scored on the new dataset's held-out test split, using the champion exactly as it is
    served (its own normaliser and alert threshold).
  * The challenger must pass the absolute quality gate AND beat the champion by ``margin`` PR-AUC.
  * The previous distribution is evaluated too (when ``previous_dataset`` is given) so a model that
    "forgot" the old regime is visible in the decision record, though it does not block promotion.

    python -m iew.mlops.retrain --new-raw-dir data/raw/sim_v2 [--previous-dataset data/processed/<id>]
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import Config, load_config
from ..data.build import build_dataset, load_manifest, load_split
from ..models.bundle import IncidentModel
from ..models.gate import evaluate_gate, load_gate_config, promote
from ..models.metrics import evaluate
from ..models.train import DEFAULT_TRACKING_URI, run_training

KEYS = ("pr_auc", "roc_auc", "row_precision", "row_recall", "false_positive_rate", "incident_recall", "median_lead_s")


def score_split(model: IncidentModel, dataset_dir: str | Path, split: str = "test") -> dict[str, float] | None:
    """Metrics of ``model`` as served (own normaliser, own threshold) on a dataset split."""
    manifest = load_manifest(dataset_dir)
    df = load_split(dataset_dir, split)
    try:
        scores = model.score(df)
    except ValueError:  # feature contract differs, so this model cannot score that data
        return None
    cfg = manifest["config"]["data"]
    ev = evaluate(df, scores, model.threshold, min_precision=0.5, interval_s=cfg["sample_interval_s"], stride=cfg["stride"])
    return {k: ev[k] for k in KEYS}


def retrain(
    new_raw_dir: str | Path,
    *,
    base_config: str | Path = "configs/sim.yaml",
    champion_path: str | Path = "models/champion.joblib",
    gate_config: str | Path | None = "configs/gate.yaml",
    margin: float = 0.02,
    models_dir: str | Path = "models",
    previous_dataset: str | Path | None = None,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    mlflow_enabled: bool = True,
    dry_run: bool = False,
    log=print,
) -> dict[str, Any]:
    models_dir = Path(models_dir)
    cfg_dict = load_config(base_config).to_dict()
    cfg_dict["data"]["raw_dir"] = str(new_raw_dir)
    cfg = Config.from_dict(cfg_dict)

    log(f"1/4 building dataset from {new_raw_dir}")
    dataset = build_dataset(cfg, log=lambda *_: None)
    manifest = load_manifest(dataset)
    log(f"    dataset {manifest['dataset_id']}: " + ", ".join(
        f"{s}={manifest['splits'][s]['rows']} rows/{manifest['splits'][s]['positives']} pos" for s in ("train", "val", "test")))

    log("2/4 training challengers")
    summary = run_training(dataset, mlflow_enabled=mlflow_enabled, tracking_uri=tracking_uri,
                           out_dir=models_dir / "challengers", log=lambda *_: None)
    challenger = IncidentModel.load(summary["bundle_path"])
    log(f"    challenger: {summary['champion']} (best validation PR-AUC)")

    log("3/4 champion vs challenger on the new held-out test split")
    champion = IncidentModel.load(champion_path)
    champ_new = score_split(champion, dataset)
    chall_new = score_split(challenger, dataset)
    checks = evaluate_gate(summary, load_gate_config(gate_config))
    gate_ok = all(c.passed for c in checks)

    reasons: list[str] = []
    if not gate_ok:
        reasons += [c.line() for c in checks if not c.passed]
    if champ_new is None:
        beats, delta = True, None
        reasons.append("champion cannot score the new data (feature contract changed)")
    else:
        delta = chall_new["pr_auc"] - champ_new["pr_auc"]
        beats = delta >= margin
        if not beats:
            reasons.append(f"challenger PR-AUC {chall_new['pr_auc']:.3f} does not beat champion {champ_new['pr_auc']:.3f} by {margin}")
    promote_it = gate_ok and beats

    previous = None
    if previous_dataset:
        previous = {"champion": score_split(champion, previous_dataset), "challenger": score_split(challenger, previous_dataset)}

    decision = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "decision": "promote" if promote_it else "reject",
        "dry_run": dry_run,
        "new_dataset_id": manifest["dataset_id"],
        "champion": {"model": champion.name, "dataset_id": champion.dataset_id},
        "challenger": {"model": summary["champion"], "dataset_id": challenger.dataset_id, "bundle": summary["bundle_path"]},
        "new_test": {"champion": champ_new, "challenger": chall_new, "pr_auc_delta": delta, "required_margin": margin},
        "previous_test": previous,
        "gate": [c.__dict__ for c in checks],
        "reasons": reasons,
    }

    log(f"4/4 decision: {decision['decision'].upper()}")
    if promote_it and not dry_run:
        archive = models_dir / "archive"
        archive.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        archived = archive / f"champion-{champion.dataset_id}-{stamp}.joblib"
        shutil.copyfile(champion_path, archived)
        promote(summary, checks, models_dir, tracking_uri if mlflow_enabled else None)
        decision["archived_previous_champion"] = str(archived)
    out_dir = models_dir / "decisions"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{decision['created_utc'].replace(':', '')}-{manifest['dataset_id']}.json"
    path.write_text(json.dumps(decision, indent=2, default=float))
    decision["decision_file"] = str(path)
    return decision


def print_decision(d: dict) -> None:
    n = d["new_test"]
    print(f"\nChampion ({d['champion']['model']}, trained on {d['champion']['dataset_id']}) vs "
          f"challenger ({d['challenger']['model']}, trained on {d['challenger']['dataset_id']})")
    for title, block in (("new test split", (n["champion"], n["challenger"])),
                         ("previous test split", (d["previous_test"]["champion"], d["previous_test"]["challenger"]) if d["previous_test"] else None)):
        if block is None:
            continue
        print(f"  {title}:")
        for who, m in zip(("champion ", "challenger"), block):
            print(f"    {who}  " + ("cannot score" if m is None else
                  f"PR-AUC {m['pr_auc']:.3f}  ROC-AUC {m['roc_auc']:.3f}  precision {m['row_precision']:.2f}  recall {m['row_recall']:.2f}  FPR {m['false_positive_rate']:.2f}"))
    print(f"\nDECISION: {d['decision'].upper()}" + (" (dry run, nothing changed)" if d["dry_run"] else ""))
    for r in d["reasons"]:
        print(f"  - {r}")
    print(f"  record: {d['decision_file']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrain on new data; promote the challenger only if it earns it.")
    ap.add_argument("--new-raw-dir", required=True)
    ap.add_argument("--base-config", default="configs/sim.yaml")
    ap.add_argument("--champion", default="models/champion.joblib")
    ap.add_argument("--gate-config", default="configs/gate.yaml")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--previous-dataset", default=None)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="evaluate and record the decision but do not promote")
    args = ap.parse_args()
    d = retrain(args.new_raw_dir, base_config=args.base_config, champion_path=args.champion, gate_config=args.gate_config,
                margin=args.margin, models_dir=args.models_dir, previous_dataset=args.previous_dataset,
                tracking_uri=args.tracking_uri, mlflow_enabled=not args.no_mlflow, dry_run=args.dry_run)
    print_decision(d)


if __name__ == "__main__":
    main()
