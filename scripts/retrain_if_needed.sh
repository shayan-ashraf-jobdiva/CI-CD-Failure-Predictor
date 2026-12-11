#!/usr/bin/env bash
# Monitor-to-retrain trigger: run the monitor, and only retrain when it recommends it.
#   monitor exit 0 -> healthy, nothing to do;  exit 3 -> retrain recommended;  anything else -> real error.
# Env: NEW_RAW (required, recording to retrain on), PRED_LOG, OUTCOMES, FORCE=true (retrain regardless),
#      RETRAIN_ARGS (e.g. "--dry-run"), DATASET (default: the dataset the champion was trained on).
set -uo pipefail

NEW_RAW="${NEW_RAW:?set NEW_RAW to the recording directory to retrain on}"
PRED_LOG="${PRED_LOG:-logs/predictions.jsonl}"
OUTCOMES="${OUTCOMES:-logs/outcomes.jsonl}"
FORCE="${FORCE:-false}"
RETRAIN_ARGS="${RETRAIN_ARGS:-}"
OUTPUT="${GITHUB_OUTPUT:-/dev/null}"
DATASET="${DATASET:-data/processed/$(python -c "import json;print(json.load(open('models/champion.json'))['dataset_id'])")}"

mkdir -p logs
if [ ! -s "$PRED_LOG" ] || [ ! -s "$OUTCOMES" ]; then
  if [ "$FORCE" != "true" ]; then
    echo "No prediction/outcome logs at $PRED_LOG / $OUTCOMES: nothing to monitor, skipping."
    echo "triggered=false" >> "$OUTPUT"; echo "reason=no_logs" >> "$OUTPUT"
    exit 0
  fi
  echo "No logs, but FORCE=true: retraining without a monitor verdict."
  retrain=true
else
  python -m iew.mlops.monitor --dataset "$DATASET" --bundle models/champion.joblib \
    --pred-log "$PRED_LOG" --outcomes "$OUTCOMES" --out logs/monitor.json --fail-on-retrain
  code=$?
  case "$code" in
    0) retrain=false ;;
    3) retrain=true ;;
    *) echo "monitor failed with exit code $code"; exit "$code" ;;
  esac
  if [ "$retrain" = "false" ] && [ "$FORCE" = "true" ]; then echo "Monitor is quiet, but FORCE=true."; retrain=true; fi
fi

if [ "$retrain" != "true" ]; then
  echo "Monitor: no retrain needed."
  echo "triggered=false" >> "$OUTPUT"; echo "reason=healthy" >> "$OUTPUT"
  exit 0
fi

echo "Retrain triggered."
echo "triggered=true" >> "$OUTPUT"
# shellcheck disable=SC2086
python -m iew.mlops.retrain --new-raw-dir "$NEW_RAW" --base-config configs/sim.yaml \
  --previous-dataset "$DATASET" $RETRAIN_ARGS || exit $?

# Tell the deploy job whether a new champion was actually promoted (not just recommended, not a dry run).
promoted=$(python - <<'PY'
import json, pathlib
files = sorted(pathlib.Path("models/decisions").glob("*.json"), key=lambda p: p.stat().st_mtime)
d = json.loads(files[-1].read_text()) if files else {}
print("true" if d.get("decision") == "promote" and not d.get("dry_run") else "false")
PY
)
echo "promoted=$promoted" >> "$OUTPUT"
echo "Promoted: $promoted"
