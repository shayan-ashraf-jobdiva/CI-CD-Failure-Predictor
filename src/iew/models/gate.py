"""Model quality gate: decides whether a freshly trained champion may be promoted.

Checks run on the held-out **test** metrics recorded by ``iew.models.train``:
  * absolute floor on PR-AUC
  * lift over the static-threshold baseline (the model must beat what an ops team already has)
  * lift over the positive base rate (PR-AUC of a random scorer equals the base rate)
  * validation-to-test gap (a large drop signals overfitting to the validation split)

Promotion copies the bundle to ``models/champion.joblib`` (what the API image bakes in) with a
sidecar ``champion.json`` recording provenance, and optionally moves the MLflow alias ``champion``.
"""
from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

DEFAULTS = {
    "min_test_pr_auc": 0.50,
    "min_lift_over_baseline": 0.20,
    "min_ratio_to_base_rate": 2.0,
    "max_val_test_gap": 0.30,
}
BASELINE = "zscore_baseline"


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    value: float
    limit: float
    detail: str

    def line(self) -> str:
        return f"[{'PASS' if self.passed else 'FAIL'}] {self.name}: {self.detail}"


def load_gate_config(path: str | Path | None) -> dict[str, float]:
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown gate settings: {sorted(unknown)}")
    return cfg


def _ok(x: float) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def evaluate_gate(summary: dict[str, Any], cfg: dict[str, float]) -> list[Check]:
    champ = summary["champion"]
    res = summary["results"][champ]
    test, val = res["test"], res["val"]
    pr, base_rate = test["pr_auc"], test["positive_rate"]
    checks = [
        Check("min_test_pr_auc", _ok(pr) and pr >= cfg["min_test_pr_auc"], pr, cfg["min_test_pr_auc"],
              f"{champ} test PR-AUC {pr:.3f} (need >= {cfg['min_test_pr_auc']})"),
    ]
    if champ == BASELINE:
        checks.append(Check("beats_baseline", False, 0.0, cfg["min_lift_over_baseline"],
                            "the champion IS the static-threshold baseline; no learned model won"))
    elif BASELINE in summary["results"]:
        base = summary["results"][BASELINE]["test"]["pr_auc"]
        lift = pr - base
        checks.append(Check("min_lift_over_baseline", _ok(lift) and lift >= cfg["min_lift_over_baseline"], lift,
                            cfg["min_lift_over_baseline"],
                            f"PR-AUC {pr:.3f} vs baseline {base:.3f}: lift {lift:+.3f} (need >= {cfg['min_lift_over_baseline']})"))
    ratio = pr / base_rate if _ok(pr) and _ok(base_rate) and base_rate > 0 else float("nan")
    checks.append(Check("min_ratio_to_base_rate", _ok(ratio) and ratio >= cfg["min_ratio_to_base_rate"], ratio,
                        cfg["min_ratio_to_base_rate"],
                        f"PR-AUC is {ratio:.1f}x the base rate {base_rate:.3f} (need >= {cfg['min_ratio_to_base_rate']}x)"))
    gap = val["pr_auc"] - pr
    checks.append(Check("max_val_test_gap", _ok(gap) and gap <= cfg["max_val_test_gap"], gap, cfg["max_val_test_gap"],
                        f"val {val['pr_auc']:.3f} -> test {pr:.3f}: gap {gap:+.3f} (allow <= {cfg['max_val_test_gap']})"))
    return checks


def promote(summary: dict[str, Any], checks: list[Check], models_dir: str | Path = "models",
            tracking_uri: str | None = None) -> Path:
    models_dir = Path(models_dir)
    dest = models_dir / "champion.joblib"
    shutil.copyfile(summary["bundle_path"], dest)
    meta = {
        "promoted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": summary["champion"], "dataset_id": summary["dataset_id"],
        "source_bundle": summary["bundle_path"],
        "test_metrics": {k: summary["results"][summary["champion"]]["test"].get(k) for k in ("pr_auc", "roc_auc", "positive_rate")},
        "gate": [c.__dict__ for c in checks],
    }
    (models_dir / "champion.json").write_text(json.dumps(meta, indent=2))
    version = summary.get("registered_version")
    if tracking_uri and version:
        from mlflow import MlflowClient, set_tracking_uri

        from .train import REGISTERED_NAME

        set_tracking_uri(tracking_uri)
        MlflowClient().set_registered_model_alias(REGISTERED_NAME, "champion", int(version))
    return dest
