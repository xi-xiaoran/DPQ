#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

COMPONENT_PRED_DIR="${COMPONENT_PRED_DIR:-outputs/formal_ext_components/predictions}"
COMPONENT_SUMMARY_DIR="${COMPONENT_SUMMARY_DIR:-outputs/formal_ext_components/summary}"
mkdir -p "$COMPONENT_SUMMARY_DIR"

python scripts_py/summarize_stage1.py \
  --pred-dir "$COMPONENT_PRED_DIR" \
  --out-csv "$COMPONENT_SUMMARY_DIR/component_metrics.csv"
python scripts_py/stage1_squad2_breakdown.py \
  --pred-dir "$COMPONENT_PRED_DIR" \
  --out-csv "$COMPONENT_SUMMARY_DIR/component_squad2_breakdown.csv" \
  --out-md "$COMPONENT_SUMMARY_DIR/component_squad2_breakdown.md"
python scripts_py/stage2_boundary_metrics.py \
  --pred-dir "$COMPONENT_PRED_DIR" \
  --out-csv "$COMPONENT_SUMMARY_DIR/component_boundary_metrics.csv" \
  --out-md "$COMPONENT_SUMMARY_DIR/component_boundary_report.md"
python scripts_py/formal_report.py \
  --metrics-csv "$COMPONENT_SUMMARY_DIR/component_metrics.csv" \
  --boundary-csv "$COMPONENT_SUMMARY_DIR/component_boundary_metrics.csv" \
  --squad2-csv "$COMPONENT_SUMMARY_DIR/component_squad2_breakdown.csv" \
  --out-md "$COMPONENT_SUMMARY_DIR/component_report.md"
python scripts_py/component_inventory.py \
  --summary-dir "$COMPONENT_SUMMARY_DIR" \
  --metrics-csv "$COMPONENT_SUMMARY_DIR/component_metrics.csv" \
  --dataselect-metrics-csv outputs/formal_ext_dataselect/summary/dataselect_metrics.csv

echo "[component_summary_done] $COMPONENT_SUMMARY_DIR"
find "$COMPONENT_SUMMARY_DIR" -maxdepth 1 -type f | sort
