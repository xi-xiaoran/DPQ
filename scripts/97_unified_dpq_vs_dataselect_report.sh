#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

FORMAL_SUMMARY_DIR="${FORMAL_SUMMARY_DIR:-outputs/formal/summary}"
DATASELECT_SUMMARY_DIR="${DATASELECT_SUMMARY_DIR:-outputs/formal_ext_dataselect/summary}"
UNIFIED_OUT_DIR="${UNIFIED_OUT_DIR:-outputs/formal_ext_dataselect/summary/unified_comparison}"

python scripts_py/unified_dpq_vs_dataselect.py \
  --formal-summary-dir "$FORMAL_SUMMARY_DIR" \
  --dataselect-summary-dir "$DATASELECT_SUMMARY_DIR" \
  --out-dir "$UNIFIED_OUT_DIR"

echo "[unified_done] $UNIFIED_OUT_DIR"
find "$UNIFIED_OUT_DIR" -maxdepth 1 -type f | sort
