"""Automated retraining and deployment: the closed MLOps loop, with no human step in it.

Each cycle:
  1. monitor   drift + live performance of the serving champion, against the data it was trained on
  2. retrain   only when the monitor recommends it and the cooldown has passed: build a dataset from the
               newest data, train challengers, champion-challenger comparison + quality gate
  3. deploy    only when the challenger was promoted: hot-reload the running API (POST /admin/reload)
  4. verify    the API must be healthy and serve the new champion's dataset id; otherwise the previous
               champion files are restored and the API is reloaded again (rollback)
  5. reset     the prediction log is rotated, so the next monitor judges the new model on its own traffic

Every cycle is appended to logs/autopilot.jsonl; promote/reject records also go to models/decisions/.

    ADMIN_TOKEN=... python -m iew.mlops.autopilot --new-raw-dir data/raw/sim_v2 --once
    ADMIN_TOKEN=... python -m iew.mlops.autopilot --new-raw-dir data/raw/sim_v2 --every 300

ADMIN_TOKEN must match the token the API was started with.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..config import load_config
from .live_data import logs_to_recording
from .monitor import run_monitor
from .retrain import retrain

DEFAULT_HISTORY = "logs/autopilot.jsonl"


@dataclass
class Autopilot:
    api: str
    new_raw_dir: str | Path
    admin_token: str
    base_config: str | Path = "configs/sim.yaml"
    models_dir: str | Path = "models"
    gate_config: str | Path | None = "configs/gate.yaml"
    pred_log: str | Path = "logs/predictions.jsonl"
    outcomes: str | Path = "logs/outcomes.jsonl"
    monitor_out: str | Path = "logs/monitor.json"
    history: str | Path = DEFAULT_HISTORY
    cooldown_s: float = 600.0
    margin: float = 0.02
    mlflow_enabled: bool = True
    dry_run: bool = False
    from_live_logs: bool = False   # retrain on what the API actually saw (logs), not on a fixed recording
    min_live_ticks: int = 1500     # per machine; below this the live data is too short for a fair champion-challenger test
    live_dir: str | Path = "logs/live-recording"
    http: Any = None  # requests-like client; None means the requests library (with timeouts)
    log: Callable[[str], None] = print
    last_retrain: float | None = None

    # -- helpers -----------------------------------------------------------------------------------
    def champion_dataset(self) -> Path:
        meta = json.loads((Path(self.models_dir) / "champion.json").read_text(encoding="utf-8"))
        return Path(load_config(self.base_config).to_dict()["data"]["processed_dir"]) / meta["dataset_id"]

    def _call(self, method: str, path: str, **kw):
        if self.http is None:
            import requests
            return requests.request(method, self.api + path, timeout=60, **kw)
        return getattr(self.http, method.lower())(self.api + path, **kw)

    def deploy(self, expected_dataset_id: str) -> tuple[bool, dict]:
        """Hot-reload the API, then check it is healthy and serving ``expected_dataset_id``."""
        try:
            r = self._call("POST", "/admin/reload", headers={"X-Admin-Token": self.admin_token})
            if r.status_code != 200:
                return False, {"error": f"reload returned HTTP {r.status_code}: {r.text[:200]}"}
            health = self._call("GET", "/health")
            serving = self._call("GET", "/model").json()
        except Exception as exc:  # network errors, bad JSON: all mean "not deployed"
            return False, {"error": f"{type(exc).__name__}: {exc}"}
        if health.status_code != 200:
            return False, {"error": f"health check returned HTTP {health.status_code}"}
        if serving.get("dataset_id") != expected_dataset_id:
            return False, {"error": f"API serves dataset {serving.get('dataset_id')}, expected {expected_dataset_id}"}
        return True, {"model": serving.get("name"), "dataset_id": serving["dataset_id"], "previous": r.json().get("previous")}

    def _last_retrain_from_history(self) -> float | None:
        """When the previous retrain happened, so the cooldown also holds across --once runs (cron, CI)."""
        try:
            lines = Path(self.history).read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        for line in reversed(lines):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if "retrain" in rec:
                return datetime.fromisoformat(rec["time_utc"]).timestamp() - rec.get("seconds", 0)
        return None

    def rotate_pred_log(self) -> str | None:
        p = Path(self.pred_log)
        if not p.exists():
            return None
        dest = p.with_name(f"{p.stem}-until-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}{p.suffix}")
        for _ in range(10):  # on Windows the API may hold the file for a moment while appending
            try:
                p.replace(dest)
                return str(dest)
            except PermissionError:
                time.sleep(0.2)
        return None

    # -- one cycle ---------------------------------------------------------------------------------
    def cycle(self) -> dict[str, Any]:
        t0 = time.time()
        rec = self._cycle()
        rec = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **rec,
               "seconds": round(time.time() - t0, 1)}
        rec["summary"] = describe(rec)
        path = Path(self.history)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        return rec

    def _cycle(self) -> dict[str, Any]:
        models = Path(self.models_dir)
        champion = models / "champion.joblib"
        dataset = self.champion_dataset()
        if not Path(self.pred_log).exists() or not Path(self.outcomes).exists():
            return {"action": "waiting", "champion_dataset": dataset.name, "reasons": ["no prediction/outcome logs yet"]}

        self.log("1/4 monitor")
        rep = run_monitor(dataset, champion, self.pred_log, self.outcomes)
        Path(self.monitor_out).parent.mkdir(parents=True, exist_ok=True)
        Path(self.monitor_out).write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
        dec = rep["decision"]
        out: dict[str, Any] = {"champion_dataset": dataset.name, "n_predictions": rep["n_predictions"],
                               "reasons": dec["reasons"]}
        if not dec["retrain_recommended"]:
            return out | {"action": "healthy"}
        if self.last_retrain is None:
            self.last_retrain = self._last_retrain_from_history()
        if self.last_retrain is not None and time.time() - self.last_retrain < self.cooldown_s:
            return out | {"action": "cooldown", "retry_in_s": round(self.cooldown_s - (time.time() - self.last_retrain))}

        new_raw: str | Path = self.new_raw_dir
        if self.from_live_logs:
            try:
                info = logs_to_recording(self.pred_log, self.outcomes, self.live_dir)
            except ValueError as exc:
                return out | {"action": "waiting_for_data", "reasons": out["reasons"] + [f"live logs not usable yet: {exc}"]}
            ticks = info["rows"] // max(info["machines"], 1)
            if ticks < self.min_live_ticks:
                return out | {"action": "waiting_for_data", "live_ticks": ticks,
                              "reasons": out["reasons"] + [f"collecting live data: {ticks} of {self.min_live_ticks} ticks per machine"]}
            new_raw = self.live_dir
            out["live_data"] = {"ticks_per_machine": ticks, "reference_rows": info["ref_rows"]}

        self.log("2/4 retrain (champion vs challenger + quality gate)")
        self.last_retrain = time.time()
        backup = models / "backup"
        backup.mkdir(parents=True, exist_ok=True)
        for name in ("champion.joblib", "champion.json"):
            shutil.copyfile(models / name, backup / name)
        d = retrain(new_raw, base_config=self.base_config, champion_path=champion, gate_config=self.gate_config,
                    margin=self.margin, models_dir=models, previous_dataset=dataset, mlflow_enabled=self.mlflow_enabled,
                    dry_run=self.dry_run, log=lambda m: self.log("    " + m))
        out["retrain"] = {"decision": d["decision"], "new_dataset_id": d["new_dataset_id"],
                          "pr_auc_delta": d["new_test"]["pr_auc_delta"], "reasons": d["reasons"],
                          "decision_file": d["decision_file"]}
        if d["decision"] != "promote":
            return out | {"action": "rejected"}
        if self.dry_run:
            return out | {"action": "dry_run"}

        self.log("3/4 deploy: hot-reload the API")
        ok, detail = self.deploy(d["new_dataset_id"])
        out["deploy"] = detail
        if not ok:
            self.log(f"    deploy failed ({detail['error']}); rolling back to {dataset.name}")
            for name in ("champion.joblib", "champion.json"):
                shutil.copyfile(backup / name, models / name)
            back_ok, back = self.deploy(dataset.name)
            return out | {"action": "rolled_back", "rollback": {"ok": back_ok, **back}}

        self.log("4/4 verified; prediction log rotated for the new model")
        out["rotated_log"] = self.rotate_pred_log()
        return out | {"action": "deployed"}


def describe(rec: dict) -> str:
    a = rec["action"]
    if a == "deployed":
        return f"DEPLOYED: {rec['champion_dataset']} -> {rec['deploy']['dataset_id']} ({rec['deploy']['model']}), API verified"
    if a == "rolled_back":
        return f"ROLLED BACK: deploy failed ({rec['deploy']['error']}); serving {rec['champion_dataset']} again"
    if a == "rejected":
        return "challenger REJECTED, champion kept: " + "; ".join(rec["retrain"]["reasons"])
    if a == "cooldown":
        return f"retrain recommended, but in cooldown for {rec['retry_in_s']} s more"
    if a == "dry_run":
        return "challenger would be promoted (dry run, nothing deployed)"
    if a == "waiting_for_data":
        return "retrain recommended, but " + rec["reasons"][-1]
    if a == "waiting":
        return "waiting for traffic (no prediction/outcome logs yet)"
    return f"healthy: no retrain needed ({rec.get('n_predictions', 0)} predictions checked)"


def main() -> int:
    ap = argparse.ArgumentParser(description="Monitor -> retrain -> deploy -> verify, automatically.")
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--new-raw-dir", required=True, help="newest recording to retrain on (used unless --from-live-logs)")
    ap.add_argument("--every", type=float, default=300, help="seconds between cycles")
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    ap.add_argument("--cooldown", type=float, default=600, help="minimum seconds between two retrains")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--pred-log", default="logs/predictions.jsonl")
    ap.add_argument("--outcomes", default="logs/outcomes.jsonl")
    ap.add_argument("--from-live-logs", action="store_true",
                    help="retrain on the API's own logs (needs outcomes with metrics) instead of --new-raw-dir")
    ap.add_argument("--min-live-ticks", type=int, default=1500, help="ticks per machine needed before a live-log retrain")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="decide but never promote or deploy")
    args = ap.parse_args()
    token = os.environ.get("ADMIN_TOKEN")
    if not token:
        print("Set ADMIN_TOKEN to the token the API was started with.")
        return 2
    pilot = Autopilot(api=args.api.rstrip("/"), new_raw_dir=args.new_raw_dir, admin_token=token, cooldown_s=args.cooldown,
                      margin=args.margin, pred_log=args.pred_log, outcomes=args.outcomes,
                      mlflow_enabled=not args.no_mlflow, dry_run=args.dry_run,
                      from_live_logs=args.from_live_logs, min_live_ticks=args.min_live_ticks)
    while True:
        rec = pilot.cycle()
        print(f"[{rec['time_utc']}] {rec['summary']}")
        if args.once:
            return 1 if rec["action"] == "rolled_back" else 0
        time.sleep(args.every)


if __name__ == "__main__":
    raise SystemExit(main())
