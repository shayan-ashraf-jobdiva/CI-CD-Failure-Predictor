"""Train, compare and register incident-prediction models.

    python -m iew.models.train --dataset data/processed/<dataset_id>

Protocol (no test-set peeking):
  1. Fit the per-machine normaliser on the incident-free ``reference`` split.
  2. Fit every candidate on ``train`` (Isolation Forest on ``reference``).
  3. Rank candidates by validation PR-AUC. Pick each model's alert threshold on validation
     (max recall subject to a precision target), never on test.
  4. Report test metrics for all candidates; the validation winner becomes the champion.
  5. Log everything to MLflow and register the champion bundle under alias ``champion``.
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..data.build import load_manifest, load_split
from .bundle import IncidentModel
from .metrics import evaluate, threshold_for_precision
from .normalize import MachineNormalizer
from .scorers import LightGBMScorer, build_scorers

REGISTERED_NAME = "incident-early-warning"
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


def latest_dataset(processed_dir: str | Path = "data/processed") -> Path:
    candidates = [p for p in Path(processed_dir).glob("*/manifest.json")]
    if not candidates:
        raise FileNotFoundError(f"No built dataset under {processed_dir}; run `make build` first")
    return max(candidates, key=lambda p: p.stat().st_mtime).parent


def _finite(d: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in d.items() if isinstance(v, (int, float, np.floating)) and math.isfinite(v)}


def run_training(
    dataset_dir: str | Path,
    *,
    min_precision: float = 0.5,
    seed: int = 0,
    only: list[str] | None = None,
    mlflow_enabled: bool = True,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment: str = "incident-early-warning",
    register: bool = True,
    out_dir: str | Path = "models",
    log=print,
) -> dict[str, Any]:
    dataset_dir = Path(dataset_dir)
    manifest = load_manifest(dataset_dir)
    cols = manifest["feature_columns"]
    cfg = manifest["config"]
    interval_s, stride = cfg["data"]["sample_interval_s"], cfg["data"]["stride"]

    ref, train, val, test = (load_split(dataset_dir, s) for s in ("reference", "train", "val", "test"))
    for name, frame in (("train", train), ("val", val), ("test", test)):
        if frame.empty:
            raise ValueError(f"Split '{name}' is empty; cannot train")
    if train["y"].sum() == 0:
        raise ValueError("No positive rows in train split")

    normalizer = MachineNormalizer(cols).fit(ref)
    x_ref, x_tr, x_va, x_te = (normalizer.transform(f) for f in (ref, train, val, test))
    y_tr, y_va = train["y"].to_numpy(), val["y"].to_numpy()

    results: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Any] = {}
    for scorer in build_scorers(cols, seed=seed):
        if only and scorer.name not in only:
            continue
        t0 = time.time()
        scorer.fit(x_tr, y_tr, x_va, y_va, x_ref)
        fit_s = time.time() - t0
        s_va, s_te = scorer.score(x_va), scorer.score(x_te)
        thr = threshold_for_precision(y_va, s_va, min_precision)
        kw = dict(min_precision=min_precision, interval_s=interval_s, stride=stride)
        results[scorer.name] = {
            "val": evaluate(val, s_va, thr, **kw),
            "test": evaluate(test, s_te, thr, **kw),
            "fit_seconds": fit_s,
        }
        fitted[scorer.name] = (scorer, thr)
        log(
            f"  {scorer.name:<17} val PR-AUC={results[scorer.name]['val']['pr_auc']:.3f} "
            f"test PR-AUC={results[scorer.name]['test']['pr_auc']:.3f} ({fit_s:.1f}s)"
        )

    champion = max(results, key=lambda k: _nan_to_neg(results[k]["val"]["pr_auc"]))
    scorer, thr = fitted[champion]
    bundle = IncidentModel(
        name=champion,
        normalizer=normalizer,
        scorer=scorer,
        threshold=thr,
        horizon_min=manifest["horizon_min"],
        dataset_id=manifest["dataset_id"],
        metadata={"min_precision": min_precision, "val": results[champion]["val"], "seed": seed},
    )
    bundle_path = bundle.save(Path(out_dir) / f"{champion}-{manifest['dataset_id']}.joblib")

    importance = None
    if isinstance(scorer, LightGBMScorer):
        importance = scorer.feature_importance(cols)

    summary = {
        "dataset_id": manifest["dataset_id"],
        "champion": champion,
        "min_precision": min_precision,
        "results": results,
        "bundle_path": str(bundle_path),
        "top_features": importance,
        "registered_version": None,
    }
    if mlflow_enabled:
        summary["registered_version"] = _log_mlflow(
            summary, manifest, bundle_path, tracking_uri, experiment, register, seed
        )
    return summary


def _nan_to_neg(v: float) -> float:
    return v if isinstance(v, float) and math.isfinite(v) else -1.0


def _log_mlflow(summary, manifest, bundle_path, tracking_uri, experiment, register, seed):
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    tags = {"dataset_id": manifest["dataset_id"], "raw_data_fingerprint": manifest["raw_data_fingerprint"][:16]}
    version = None
    with mlflow.start_run(run_name=f"compare-{manifest['dataset_id']}", tags=tags) as parent:
        mlflow.log_params(
            {
                "horizon_min": manifest["horizon_min"],
                "windows": manifest["config"]["features"]["windows"],
                "stride": manifest["config"]["data"]["stride"],
                "min_precision": summary["min_precision"],
                "n_features": len(manifest["feature_columns"]),
                "seed": seed,
            }
        )
        mlflow.log_dict(manifest, "dataset_manifest.json")
        for name, res in summary["results"].items():
            with mlflow.start_run(run_name=name, nested=True, tags=tags):
                mlflow.log_param("model", name)
                mlflow.log_metrics(_finite({**{f"val_{k}": v for k, v in res["val"].items()},
                                            **{f"test_{k}": v for k, v in res["test"].items()},
                                            "fit_seconds": res["fit_seconds"]}))
        champ = summary["champion"]
        mlflow.set_tag("champion", champ)
        mlflow.log_metrics(_finite({f"champion_val_{k}": v for k, v in summary["results"][champ]["val"].items()}))
        mlflow.log_metrics(_finite({f"champion_test_{k}": v for k, v in summary["results"][champ]["test"].items()}))
        mlflow.log_artifact(str(bundle_path), artifact_path="bundle")
        if summary["top_features"]:
            mlflow.log_dict(dict(summary["top_features"]), "top_features.json")

        if register:
            client = MlflowClient()
            try:
                client.create_registered_model(REGISTERED_NAME)
            except Exception:  # already exists
                pass
            source = f"{parent.info.artifact_uri}/bundle/{Path(bundle_path).name}"
            mv = client.create_model_version(
                REGISTERED_NAME, source=source, run_id=parent.info.run_id,
                tags={"dataset_id": manifest["dataset_id"], "model": champ},
            )
            client.set_registered_model_alias(REGISTERED_NAME, "candidate", mv.version)
            version = int(mv.version)
    return version


def print_table(summary: dict[str, Any], min_precision: float) -> None:
    key = f"recall_at_p{int(min_precision * 100)}"
    print(f"\nTest-set comparison (alert threshold chosen on validation for precision >= {min_precision:.0%}):")
    head = f"{'model':<17}{'PR-AUC':>8}{'ROC-AUC':>9}{key:>14}{'inc.recall':>12}{'lead(s)':>9}{'FPR':>8}"
    print(head)
    print("-" * len(head))
    for name, res in summary["results"].items():
        t = res["test"]
        star = " *" if name == summary["champion"] else ""
        print(
            f"{name + star:<17}{t['pr_auc']:>8.3f}{t['roc_auc']:>9.3f}{t[key]:>14.3f}"
            f"{t['incident_recall']:>12.2f}{t['median_lead_s']:>9.0f}{t['false_positive_rate']:>8.2f}"
        )
    t = summary["results"][summary["champion"]]["test"]
    print(f"\n* champion (best validation PR-AUC). Test incidents: {t['n_incidents']}, warned: {t['n_warned']}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train and compare incident-prediction models.")
    p.add_argument("--dataset", default=None, help="dataset directory (default: most recently built)")
    p.add_argument("--min-precision", type=float, default=0.5)
    p.add_argument("--only", nargs="*", default=None, help="subset of: zscore_baseline isolation_forest logistic lightgbm")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    p.add_argument("--experiment", default="incident-early-warning")
    p.add_argument("--out-dir", default="models")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    dataset = Path(args.dataset) if args.dataset else latest_dataset()
    print(f"Dataset: {dataset}")
    summary = run_training(
        dataset,
        min_precision=args.min_precision,
        seed=args.seed,
        only=args.only,
        mlflow_enabled=not args.no_mlflow,
        tracking_uri=args.tracking_uri,
        experiment=args.experiment,
        out_dir=args.out_dir,
    )
    print_table(summary, args.min_precision)
    if summary["top_features"]:
        print("\nTop LightGBM features (gain):")
        for name, gain in summary["top_features"][:10]:
            print(f"  {name:<22}{gain:>12.1f}")
    print(f"\nBundle: {summary['bundle_path']}")
    if summary["registered_version"]:
        print(f"MLflow: registered '{REGISTERED_NAME}' v{summary['registered_version']} (alias 'candidate'); "
              f"browse with: mlflow ui --backend-store-uri {args.tracking_uri}")
    out = Path(args.out_dir) / f"summary-{summary['dataset_id']}.json"
    out.write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
