# Production Incident Early-Warning AI

MS Data Science capstone (Production AI & MLOps). Predicts, from server metrics, whether an
incident will **start within the next H minutes**, so operators get a warning before users are hit.

**Status: Stages 1-4 done (data, models + tracking, instrumented fleet, prediction API + CI/CD). Next: drift detection and the retrain / champion-challenger loop.**

| Stage | Scope | Status |
|---|---|---|
| 1 | Data pipeline: source, validation, horizon labels, features, time split, versioned output, tests | done |
| 2 | Models: z-score baseline, Isolation Forest, logistic, LightGBM; MLflow tracking and registry | done (see finding below) |
| 3 | FastAPI prediction service, quality gate + promotion, Dockerfile, GitHub Actions CI/CD | done (workflow and image not run here, see below) |
| 4 | Instrumented service, load generator, fault injection, recorded dataset; Prometheus + Grafana compose stack | done (compose stack written, not run here: no Docker daemon in the build sandbox) |
| 5 | CI/CD with GitHub Actions | |
| 6 | Drift detection (Evidently) and scheduled retrain / champion-challenger promotion | |

## Quick start

```bash
pip install -e ".[dev]"
make test                          # 113 tests, no data needed
make build-synthetic               # offline smoke run on generated data
make download && make build        # real Server Machine Dataset (~460 MB raw)
```

Quicker first look: `python scripts/download_smd.py --machines machine-1-1 machine-1-2`
and set `data.machines` in `configs/default.yaml`.

## Data pipeline

```
SMD files -> validate -> forward-fill -> horizon labels -> causal features -> purged time split -> parquet + manifest
```

Output goes to `data/processed/<dataset_id>/`, where `dataset_id` is a hash of the config plus the
raw data content. Any change to data or settings gives a new, comparable version (this is what
you point DVC / MLflow at). `manifest.json` records config, fingerprints, per-split row and
positive counts, the feature list, and validation warnings.

### Design decisions you will be asked to defend

- **Forecast-horizon label.** `y[t] = 1` if an incident *onset* falls in `(t, t+H]`. Raw anomaly
  labels say "incident happening now", which is detection, not early warning.
- **Rows inside an incident are excluded** (`labels.exclude_in_incident`). The warning is moot once it started.
- **Causal features only.** Rolling mean/std/delta/deviation over backward windows; a test proves
  that perturbing future values never changes earlier features.
- **Chronological split with purge gaps.** Labels look `H` minutes ahead, so `H` rows are dropped at
  each split boundary and at the series end, so no label peeks into the next split.
- **SMD structure.** The first half of each machine is incident-free (`reference` split, all
  negatives: useful for unsupervised models and as a drift baseline). Only the second half is
  split into train/val/test (60/20/20).
- **Validation gate.** The build aborts on missing columns, infinities, high NaN rate, bad
  timestamps, non-binary labels, or segment-order errors.

### Known limitations of SMD

- No real timestamps (synthesised at 1/min) and anonymous metrics (`m00`..`m37`), so there is no
  CPU/memory/latency semantics. Stage 4 (own instrumented app) covers the live demo.
- Incidents are few. On the full dataset, with horizon 10 and stride 5, positives are roughly
  349 / 170 / 134 rows in train / val / test (about 0.4-0.65%), and adjacent positive rows come
  from the same incident. Evaluate **per incident** (was it warned in time?) as well as per row,
  and report PR-AUC, not accuracy.
- Several metrics are constant on some machines (reported as warnings).

## Models and experiment tracking (Stage 2)

```bash
make train            # compares all models on the latest built dataset, logs to MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
make diagnose         # is there warning signal before incidents? (see finding)
```

Protocol: features are z-scored per machine against its own incident-free reference period;
candidates are ranked by **validation** PR-AUC; each model's alert threshold is picked on
validation (max recall at precision >= 50%); the test split is only reported, never tuned on.
The champion is saved as a bundle (normaliser + model + threshold + dataset id) and registered
in MLflow as `incident-early-warning` with alias `candidate`.

| Model | Role |
|---|---|
| `zscore_baseline` | what a static-threshold alert does: max abs z-score over raw metrics |
| `isolation_forest` | unsupervised; fitted on the reference (normal-only) split |
| `logistic` | linear, class-weighted |
| `lightgbm` | gradient boosting, early stopping on validation PR-AUC |

Metrics: PR-AUC, ROC-AUC, recall at fixed precision, and operational ones per **incident**
(share of incidents warned before onset, median lead time, false alarms per machine-day).

### Finding: SMD supports detection, not early warning

Real SMD results (horizon 10 min, 67 test incidents): every model, including LightGBM, scores
PR-AUC about 0.005 against a 0.5% base rate (ROC-AUC about 0.5). This is not a pipeline bug:
`make diagnose` shows the same normalised features detect an incident *in progress* (median
ROC-AUC 0.77 across 28 machines), but the anomaly score is nearly flat before onset
(4.4 at 4-10 min out vs 4.3 at 31-120 min out). SMD incidents are short (median 11 min) and abrupt.
On synthetic data with a planted ramp the same code reaches PR-AUC about 0.8, which only proves the
code can learn a precursor when one exists.

Consequence for the project: use SMD for the *detection* baseline and the pipeline/MLOps demo, and
generate the early-warning evidence from our own instrumented app with injected gradual faults
(memory leak, CPU saturation, latency creep) in Stage 4.

## Simulated fleet (Stage 4): our own labelled data

SMD cannot support the early-warning claim (see finding above), so we record our own data.
`iew.sim` runs a small shop service (FastAPI, Prometheus metrics, a DB connection pool, a downstream
call) under open-loop traffic, injects faults, scrapes `/metrics` every second and labels incidents
from the service's own **SLO**: p95 latency > 0.5 s or error ratio > 5% over a 10 s window. The SLO
columns define the label only; they are never model inputs. Ground truth (the fault log) lives in a
separate file, and the services do not expose it in `/metrics`.

```bash
make record           # 4 services x 50 min, ~29 faults each (add --probe for a quick check)
make build-sim        # configs/sim.yaml: 1 row = 1 s, horizon 10 s, windows 5/15/60 s
python -m iew.models.train --dataset data/processed/<id>
python scripts/evaluate_by_fault.py --dataset data/processed/<id> --bundle models/<model>.joblib --max-fpr 0.05
make up               # Prometheus + Grafana demo (Docker): http://localhost:3000
```

Fault kinds: `memory_leak`, `cpu_saturation`, `latency_creep`, `db_contention`, `error_burst`
(gradual ramps of 25-45 s) and `abrupt_outage` (instant, deliberately unpredictable, about 20% of faults).

### Results (recording `data/raw/sim`: 4 machines, 123 SLO incidents, 25 in the test split)

| Model | Test PR-AUC | Test ROC-AUC | Recall @ precision 50% |
|---|---|---|---|
| z-score baseline | 0.212 | 0.500 | 0.00 |
| Isolation Forest | 0.382 | 0.655 | 0.20 |
| **Logistic (champion on validation)** | **0.670** | 0.828 | 0.63 |
| LightGBM | 0.648 | 0.782 | 0.58 |

Base rate of positives is 21%, so the static-threshold baseline is at chance, and the learned
models carry real signal. Per fault kind, lead time is the informative number: gradual faults get
6-10 s of notice (capped by the 10 s horizon), while `abrupt_outage` gets about 2 s, which is the lag
of the SLO window, i.e. detection, not forecasting.

### Read this before quoting results

- **Incident-level recall is saturated and not informative here**: any alert within a 10-row window
  counts as "warned", and at this false-positive rate chance alone warns about 73% of incidents
  (`chance_recall` column). Quote PR-AUC and lead time instead.
- **Small test set**: 25 incidents (2-8 per fault kind). Per-kind numbers are anecdotal.
- **The false-positive rate drifts** between validation (5% target) and test (12% actual).
- **Faults are injected by design with ramps**, so precursors exist by construction. What the experiment
  shows is that the pipeline and models find such precursors in real resource metrics; it does not show
  that real production incidents are equally predictable.
- **Modelled consequences**: memory exhaustion and CPU starvation add a modelled latency penalty (the
  OS scheduler kept the request loop responsive under CPU hogs on this box). The metric signatures
  (RSS, process CPU, event-loop lag, pool occupancy, in-flight) are real measurements.
- **Noisy neighbours**: 4 services share 2 cores, so one service's CPU fault can disturb its neighbour.
  The fault-to-incident matching found no unmatched incidents in this recording.
- **Time-dense timeline**: a fault roughly every 90 s means "false alarms per day" cannot be
  extrapolated; use false-positive rate.
- Compose files (`deploy/`) were syntax-checked but not run in the build sandbox.

## Prediction API and CI/CD (Stage 3)

```bash
make gate             # quality gate on the newest training run; promotes models/champion.joblib if it passes
make serve            # API on :8000
make smoke            # contract + training/serving parity check against the running API
python scripts/live_e2e.py   # live service + feeder + API, two injected faults (needs `make serve` running)
```

The API receives **raw metric ticks** and builds the same causal rolling-window features as training
from a short per-machine buffer, so there is no training/serving skew (a test and the smoke test
replay recorded data and require scores equal to the offline ones, max diff about 1e-6).

```bash
curl localhost:8000/model                       # input contract: raw metrics, windows, warm-up length
curl -X POST localhost:8000/ingest -H 'content-type: application/json' \
     -d '{"machine":"svc-1","metrics":{"req_rate":25,"err_rate":0,...}}'   # 61 ticks of warm-up, then risk_score + alert
curl localhost:8000/metrics                     # Prometheus: latency, alert counts, per-machine risk, HTTP errors
```

Also: `POST /predict/batch` (score pre-computed feature rows), `GET /health` (503 if no model),
and a JSONL prediction log (`PRED_LOG_PATH`) that Stage 6 uses to measure live performance.
The model comes from `MODEL_PATH` (baked into the Docker image) or the MLflow registry alias `champion`.

**Quality gate** (`configs/gate.yaml`, `scripts/model_gate.py`, exit code 1 on failure) checks the held-out
test split: PR-AUC floor, lift over the static-threshold baseline, ratio to the positive base rate,
and the validation-to-test gap. It passes the recorded fleet model (PR-AUC 0.67, 3.2x base rate) and
**rejects the SMD run** (PR-AUC 0.007), so a model that cannot beat chance is never promoted.

**CI/CD** (`.github/workflows/ci.yml`): `test` -> `train-and-gate` (rebuild dataset from the committed
recording, train with MLflow tracking, gate, promote, API smoke test) -> `docker` (build the image with
the champion baked in, smoke-test the container, push to GHCR on `main`).

What was and was not verified here: every step of the pipeline was replayed locally (build, train, gate,
promote, serve, smoke test), and the workflow and compose YAML parse. The GitHub Actions run and
the Docker builds were **not** executed (no Actions runner or Docker daemon in the build sandbox), so
expect to fix small environment issues on the first real run.

### Live end-to-end result (`scripts/live_e2e.py`, one service, two faults)

| Fault | Fault injected | Model alert | SLO breached | Notice before breach |
|---|---|---|---|---|
| memory_leak (40 s ramp) | t=80 s | t=81 s | t=112 s | 31 s |
| db_contention (40 s ramp) | t=190 s | t=193 s | t=221 s | 28 s |

Caveats: two faults only, both gradual and of kinds the model was trained on. The alert also
**flapped** a few times in healthy stretches (for example t=169, 186, 269-286 s), so a production
deployment needs alert smoothing (for example "k of the last n ticks") and a cooldown; that is now
implemented in Stage 6 (see below). The alert at t=186 s fired 4 s before the DB fault was injected, which is a false alarm.

## Monitoring and the retrain loop (Stage 6)

```
API logs (predictions + outcomes) -> monitor (drift + live PR-AUC) -> retrain on new data
   -> champion-challenger on the same held-out split -> promote (archive old) or reject -> POST /admin/reload
```

- **Alert smoothing** (`serve/smoothing.py`): "k of the last n ticks" plus cooldown, via `ALERT_K/ALERT_N/ALERT_COOLDOWN`.
  `/ingest` returns both `alert` (smoothed) and `raw_alert`. `make tune-smoothing` picks settings on validation.
  On the current champion the tuner kept k=1,n=1: any k>=2 cost too much incident recall, so smoothing is available but off.
- **Drift** (`mlops/monitor.py`): own PSI (reference-decile bins) + KS test per raw metric against the training dataset;
  dataset drift when >=30% of metrics drift. We did not use Evidently to keep dependencies small.
- **Live performance**: prediction log joined with outcome log (`feeder --outcome-log`); the newest `horizon` ticks per machine are
  dropped because their labels are not known yet.
- **Retrain** (`mlops/retrain.py`): trains on the new recording only, scores champion and challenger on the new held-out split,
  must pass the quality gate and beat the champion by `--margin` (0.02 PR-AUC). Every decision is written to `models/decisions/`.
- **Redeploy**: `POST /admin/reload` with `X-Admin-Token` (403 if `ADMIN_TOKEN` unset, 401 if wrong) swaps the model without a restart.
- `make drift-demo` runs the whole loop in a sandbox (`logs/demo`). `.github/workflows/retrain.yml` schedules it (**untested**).

**Demo result (`data/raw/sim_v2`, traffic raised from ~24 to ~32 req/s):** drift flagged on 8 of 11 metrics; live PR-AUC 0.763
(reference 0.67) so performance did *not* degrade; the retrain decision came from drift alone. Challenger PR-AUC 0.742 vs champion 0.702
on the new test split, so it was promoted and hot-reloaded. 

**Caveats (read these):**
- The drift is simulated by changing traffic, and the recording is fault-dense (~38% of ticks in violation), so several "drifted"
  metrics (error rate, DB waiting) are partly incident rows, not pure covariate shift. Drift on its own is a weak retrain trigger here.
- The new test split is small (598 rows, 90 positives), so a 0.04 PR-AUC gain is within noise. The challenger was *worse* than the
  champion on the old test split (0.603 vs 0.670); the loop optimises for the new regime and can forget the old one.
- Retraining uses new data only (no replay of old data).
- The GitHub workflow and Docker images were never executed here.

## Layout

```
configs/        default.yaml (SMD), synthetic.yaml (offline)
scripts/        tune_smoothing.py, drift_demo.py, download_smd.py, diagnose_precursors.py, evaluate_by_fault.py, model_gate.py, smoke_test.py, live_e2e.py
deploy/         Dockerfile (sim), Dockerfile.api, docker-compose.yml, prometheus.yml, grafana/ (datasource + dashboard)
.github/        workflows/ci.yml
src/iew/        config.py, data/{smd,synthetic,validate,labels,features,split,build}.py,
                models/{normalize,scorers,metrics,bundle,train}.py,
                sim/{faults,app,loadgen,collector,fleet,chaos,analysis}.py, data/sim.py,
                serve/{app,loading,feeder,smoothing}.py, models/gate.py, mlops/{monitor,retrain}.py
tests/          labels, features (causality), split (leakage), validation, SMD loader, build,
                metrics (hand-computed), normaliser, training protocol, bundle, MLflow registry
```
