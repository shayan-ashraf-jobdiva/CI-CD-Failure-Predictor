PY ?= python
export PYTHONPATH := src
DATASET ?= data/processed/6f479210a485

.PHONY: reset-demo gate serve smoke docker-api install download build build-synthetic record build-sim train diagnose up test

install:
	$(PY) -m pip install -e ".[dev]"

# Fetch the Server Machine Dataset (all 28 machines). For a quick start:
#   python scripts/download_smd.py --machines machine-1-1 machine-1-2
download:
	$(PY) scripts/download_smd.py

build:
	$(PY) -m iew.data.build --config configs/default.yaml

# Offline smoke run on generated data (no download needed)
build-synthetic:
	$(PY) -m iew.data.build --config configs/synthetic.yaml

# Record our own instrumented fleet (4 services, ~50 min; add --probe for a 1-minute-per-fault check)
record:
	$(PY) -m iew.sim.fleet --out data/raw/sim --instances 4 --duration 3000 --ref 300

build-sim:
	$(PY) -m iew.data.build --config configs/sim.yaml

# Live Prometheus + Grafana demo (needs Docker)
up:
	docker compose -f deploy/docker-compose.yml up --build

# Compare models on the most recently built dataset; logs to MLflow (mlflow.db)
train:
	$(PY) -m iew.models.train

# Is there warning signal before incidents, or only during them?
diagnose:
	$(PY) scripts/diagnose_precursors.py

# Quality gate on the newest training summary; promotes models/champion.joblib when it passes
gate:
	$(PY) scripts/model_gate.py --promote

# Prediction API on :8000 (needs models/champion.joblib)
serve:
	MODEL_PATH=models/champion.joblib $(PY) -m uvicorn --factory iew.serve.app:create_app --port 8000

# Contract + train/serve parity check against a running API
smoke:
	$(PY) scripts/smoke_test.py --api http://localhost:8000 --bundle models/champion.joblib

docker-api:
	docker build -f deploy/Dockerfile.api -t iew-api .

test:
	$(PY) -m pytest -q

# ---- Stage 6: monitoring and the retrain loop ----
# Drift + live performance from API logs (exit 3 when retraining is recommended)
monitor:
	$(PY) -m iew.mlops.monitor --dataset $(DATASET) --bundle models/champion.joblib \
	  --pred-log logs/predictions.jsonl --outcomes logs/outcomes.jsonl --out logs/monitor.json --fail-on-retrain

# Retrain on NEW_RAW=data/raw/<recording>; promotes only if challenger beats champion (add ARGS=--dry-run to preview)
retrain:
	$(PY) -m iew.mlops.retrain --new-raw-dir $(NEW_RAW) --base-config configs/sim.yaml --previous-dataset $(DATASET) $(ARGS)

tune-smoothing:
	$(PY) scripts/tune_smoothing.py --dataset $(DATASET) --bundle models/champion.joblib

# Full loop in a sandbox: replay drifted traffic -> monitor -> retrain -> hot reload
drift-demo:
	$(PY) scripts/drift_demo.py --new-raw-dir data/raw/sim_v2

# Monitor, then retrain only if the monitor recommends it (what the scheduled workflow runs)
retrain-if-needed:
	NEW_RAW=$(NEW_RAW) RETRAIN_ARGS="$(ARGS)" bash scripts/retrain_if_needed.sh

# Automated loop against a running API: monitor -> retrain if needed -> hot-deploy -> verify (rollback on failure)
# Needs ADMIN_TOKEN (same as the API). ARGS=--once for a single cycle, ARGS=--dry-run to never deploy.
autopilot:
	$(PY) -m iew.mlops.autopilot --new-raw-dir $(NEW_RAW) $(ARGS)

# Back to the demo starting state (logistic champion, clean logs); run before every rehearsal
reset-demo:
	$(PY) scripts/reset_demo.py
