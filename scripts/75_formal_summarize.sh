#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh
FORMAL_PRED_DIR="${FORMAL_PRED_DIR:-outputs/formal/predictions}"
FORMAL_SUMMARY_DIR="${FORMAL_SUMMARY_DIR:-outputs/formal/summary}"
mkdir -p "$FORMAL_SUMMARY_DIR"
python scripts_py/summarize_stage1.py --pred-dir "$FORMAL_PRED_DIR" --out-csv "$FORMAL_SUMMARY_DIR/formal_metrics.csv"
python scripts_py/stage1_squad2_breakdown.py --pred-dir "$FORMAL_PRED_DIR" --out-csv "$FORMAL_SUMMARY_DIR/formal_squad2_breakdown.csv" --out-md "$FORMAL_SUMMARY_DIR/formal_squad2_breakdown.md"
python scripts_py/stage2_boundary_metrics.py --pred-dir "$FORMAL_PRED_DIR" --out-csv "$FORMAL_SUMMARY_DIR/formal_boundary_metrics.csv" --out-md "$FORMAL_SUMMARY_DIR/formal_boundary_report.md"
python scripts_py/formal_report.py --metrics-csv "$FORMAL_SUMMARY_DIR/formal_metrics.csv" --boundary-csv "$FORMAL_SUMMARY_DIR/formal_boundary_metrics.csv" --squad2-csv "$FORMAL_SUMMARY_DIR/formal_squad2_breakdown.csv" --out-md "$FORMAL_SUMMARY_DIR/formal_report.md"
echo "[formal_summary_done] $FORMAL_SUMMARY_DIR"
