#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

DATASELECT_PRED_DIR="${DATASELECT_PRED_DIR:-outputs/formal_ext_dataselect/predictions}"
DATASELECT_SUMMARY_DIR="${DATASELECT_SUMMARY_DIR:-outputs/formal_ext_dataselect/summary}"
mkdir -p "$DATASELECT_SUMMARY_DIR"

python scripts_py/summarize_stage1.py \
  --pred-dir "$DATASELECT_PRED_DIR" \
  --out-csv "$DATASELECT_SUMMARY_DIR/dataselect_metrics.csv"
python scripts_py/stage1_squad2_breakdown.py \
  --pred-dir "$DATASELECT_PRED_DIR" \
  --out-csv "$DATASELECT_SUMMARY_DIR/dataselect_squad2_breakdown.csv" \
  --out-md "$DATASELECT_SUMMARY_DIR/dataselect_squad2_breakdown.md"
python scripts_py/stage2_boundary_metrics.py \
  --pred-dir "$DATASELECT_PRED_DIR" \
  --out-csv "$DATASELECT_SUMMARY_DIR/dataselect_boundary_metrics.csv" \
  --out-md "$DATASELECT_SUMMARY_DIR/dataselect_boundary_report.md"
python scripts_py/formal_report.py \
  --metrics-csv "$DATASELECT_SUMMARY_DIR/dataselect_metrics.csv" \
  --boundary-csv "$DATASELECT_SUMMARY_DIR/dataselect_boundary_metrics.csv" \
  --squad2-csv "$DATASELECT_SUMMARY_DIR/dataselect_squad2_breakdown.csv" \
  --out-md "$DATASELECT_SUMMARY_DIR/dataselect_report.md"
python scripts_py/dataselect_inventory.py \
  --summary-dir "$DATASELECT_SUMMARY_DIR" \
  --metrics-csv "$DATASELECT_SUMMARY_DIR/dataselect_metrics.csv"

echo "[dataselect_summary_done] $DATASELECT_SUMMARY_DIR"
find "$DATASELECT_SUMMARY_DIR" -maxdepth 1 -type f | sort
