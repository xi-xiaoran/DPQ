#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

SOFTPROMPT_ROOT="${SOFTPROMPT_ROOT:-outputs/formal_ext_softprompt_zo}"
SOFTPROMPT_PRED_DIR="${SOFTPROMPT_PRED_DIR:-$SOFTPROMPT_ROOT/predictions}"
SOFTPROMPT_SUMMARY_DIR="${SOFTPROMPT_SUMMARY_DIR:-$SOFTPROMPT_ROOT/summary}"
FORMAL_PRED_DIR="${FORMAL_PRED_DIR:-outputs/formal/predictions}"
EXTRA_PRED_DIR="${EXTRA_PRED_DIR:-outputs/formal_ext_datasets/predictions}"
SOFTPROMPT_CALIB_FRAC="${SOFTPROMPT_CALIB_FRAC:-0.2}"
SOFTPROMPT_SEED="${SOFTPROMPT_SEED:-4242}"
mkdir -p "$SOFTPROMPT_SUMMARY_DIR"

if [ ! -d "$SOFTPROMPT_PRED_DIR" ] || ! find "$SOFTPROMPT_PRED_DIR" -type f -name '*.jsonl' | grep -q . ; then
  echo "[no_softprompt_predictions_yet] $SOFTPROMPT_PRED_DIR"
  exit 0
fi

python scripts_py/summarize_stage1.py \
  --pred-dir "$SOFTPROMPT_PRED_DIR" \
  --out-csv "$SOFTPROMPT_SUMMARY_DIR/softprompt_metrics.csv"

python scripts_py/stage1_squad2_breakdown.py \
  --pred-dir "$SOFTPROMPT_PRED_DIR" \
  --out-csv "$SOFTPROMPT_SUMMARY_DIR/softprompt_squad2_breakdown.csv" \
  --out-md "$SOFTPROMPT_SUMMARY_DIR/softprompt_squad2_breakdown.md"

python scripts_py/posthoc_direct_boundary_metrics.py \
  --posthoc-pred-dir "$SOFTPROMPT_PRED_DIR" \
  --formal-pred-dir "$FORMAL_PRED_DIR" \
  --out-csv "$SOFTPROMPT_SUMMARY_DIR/softprompt_boundary_metrics.csv" \
  --out-md "$SOFTPROMPT_SUMMARY_DIR/softprompt_boundary_report.md" \
  --calib-frac "$SOFTPROMPT_CALIB_FRAC" \
  --seed "$SOFTPROMPT_SEED" || true

python scripts_py/formal_report.py \
  --metrics-csv "$SOFTPROMPT_SUMMARY_DIR/softprompt_metrics.csv" \
  --boundary-csv "$SOFTPROMPT_SUMMARY_DIR/softprompt_boundary_metrics.csv" \
  --squad2-csv "$SOFTPROMPT_SUMMARY_DIR/softprompt_squad2_breakdown.csv" \
  --out-md "$SOFTPROMPT_SUMMARY_DIR/softprompt_report.md" || true

python scripts_py/softprompt_representative_report.py \
  --softprompt-pred-dir "$SOFTPROMPT_PRED_DIR" \
  --base-pred-dirs "$FORMAL_PRED_DIR" "$EXTRA_PRED_DIR" \
  --out-dir "$SOFTPROMPT_SUMMARY_DIR"

echo "[softprompt_summary_done] $SOFTPROMPT_SUMMARY_DIR"
find "$SOFTPROMPT_SUMMARY_DIR" -maxdepth 1 -type f | sort
