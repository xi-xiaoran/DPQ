#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

POSTHOC_OUT_DIR="${POSTHOC_OUT_DIR:-outputs/formal_ext_posthoc}"
POSTHOC_SCORE_PRED_DIR="${POSTHOC_SCORE_PRED_DIR:-$POSTHOC_OUT_DIR/predictions_score_calibrated}"
FORMAL_PRED_DIR="${FORMAL_PRED_DIR:-outputs/formal/predictions}"
POSTHOC_SUMMARY_DIR="${POSTHOC_SUMMARY_DIR:-$POSTHOC_OUT_DIR/summary}"
mkdir -p "$POSTHOC_SUMMARY_DIR"

if ! find "$POSTHOC_SCORE_PRED_DIR" -type f -name '*.jsonl' | grep -q . ; then
  echo "[no_score_posthoc_predictions] $POSTHOC_SCORE_PRED_DIR" >&2
  exit 2
fi

python scripts_py/summarize_stage1.py \
  --pred-dir "$POSTHOC_SCORE_PRED_DIR" \
  --out-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_metrics.csv"
python scripts_py/stage1_squad2_breakdown.py \
  --pred-dir "$POSTHOC_SCORE_PRED_DIR" \
  --out-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_squad2_breakdown.csv" \
  --out-md "$POSTHOC_SUMMARY_DIR/posthoc_score_squad2_breakdown.md"

python scripts_py/posthoc_direct_boundary_metrics.py \
  --posthoc-pred-dir "$POSTHOC_SCORE_PRED_DIR" \
  --formal-pred-dir "$FORMAL_PRED_DIR" \
  --out-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_boundary_metrics.csv" \
  --out-md "$POSTHOC_SUMMARY_DIR/posthoc_score_boundary_report.md"

python scripts_py/formal_report.py \
  --metrics-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_metrics.csv" \
  --boundary-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_boundary_metrics.csv" \
  --squad2-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_squad2_breakdown.csv" \
  --out-md "$POSTHOC_SUMMARY_DIR/posthoc_score_report.md"

echo "[posthoc_score_summary_done] $POSTHOC_SUMMARY_DIR"
find "$POSTHOC_SUMMARY_DIR" -maxdepth 1 -type f | sort
