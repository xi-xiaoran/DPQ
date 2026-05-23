#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

EXTRA_PRED_DIR="${EXTRA_PRED_DIR:-outputs/formal_ext_datasets/predictions}"
EXTRA_SUMMARY_DIR="${EXTRA_SUMMARY_DIR:-outputs/formal_ext_datasets/summary}"
EXTRA_MODELS="${EXTRA_MODELS:-qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03}"
EXTRA_DATASETS="${EXTRA_DATASETS:-arc_easy boolq piqa hellaswag openbookqa commonsenseqa}"
mkdir -p "$EXTRA_SUMMARY_DIR"

python scripts_py/summarize_stage1.py \
  --pred-dir "$EXTRA_PRED_DIR" \
  --out-csv "$EXTRA_SUMMARY_DIR/extra_metrics.csv"
python scripts_py/stage2_boundary_metrics.py \
  --pred-dir "$EXTRA_PRED_DIR" \
  --out-csv "$EXTRA_SUMMARY_DIR/extra_boundary_metrics.csv" \
  --out-md "$EXTRA_SUMMARY_DIR/extra_boundary_report.md"
python scripts_py/extra_inventory.py \
  --pred-dir "$EXTRA_PRED_DIR" \
  --summary-dir "$EXTRA_SUMMARY_DIR" \
  --models "$EXTRA_MODELS" \
  --datasets "$EXTRA_DATASETS"
python scripts_py/extra_summary_report.py \
  --metrics-csv "$EXTRA_SUMMARY_DIR/extra_metrics.csv" \
  --boundary-csv "$EXTRA_SUMMARY_DIR/extra_boundary_metrics.csv" \
  --inventory-md "$EXTRA_SUMMARY_DIR/extra_inventory.md" \
  --out-md "$EXTRA_SUMMARY_DIR/extra_report.md"

echo "[extra_summary_done] $EXTRA_SUMMARY_DIR"
