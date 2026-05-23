#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

EXTRA_ROOT="${EXTRA_ROOT:-outputs/formal_ext_datasets}"
EXTRA_PRED_DIR="${EXTRA_PRED_DIR:-$EXTRA_ROOT/predictions}"
EXTRA_SUMMARY_DIR="${EXTRA_SUMMARY_DIR:-$EXTRA_ROOT/summary}"
EXTRA_TEMP_PRED_DIR="${EXTRA_TEMP_PRED_DIR:-$EXTRA_ROOT/predictions_temperature_scaled}"
EXTRA_POSTHOC_PRED_DIR="${EXTRA_POSTHOC_PRED_DIR:-$EXTRA_ROOT/predictions_score_calibrated}"
EXTRA_POSTHOC_SUMMARY_DIR="${EXTRA_POSTHOC_SUMMARY_DIR:-$EXTRA_ROOT/summary_posthoc}"
EXTRA_POSTHOC_BASE_METHODS="${EXTRA_POSTHOC_BASE_METHODS:-all}"
EXTRA_POSTHOC_CALIBRATORS="${EXTRA_POSTHOC_CALIBRATORS:-vector,matrix,dirichlet,isotonic,adaptive_temp,option_bias}"
POSTHOC_CALIB_FRAC="${POSTHOC_CALIB_FRAC:-0.2}"
POSTHOC_SEED="${POSTHOC_SEED:-4242}"

mkdir -p "$EXTRA_SUMMARY_DIR" "$EXTRA_POSTHOC_SUMMARY_DIR"

# Temperature scaling over all completed extra-dataset predictions. This writes fair holdout originals and _tempscaled variants.
python scripts_py/temperature_scaling_baseline.py \
  --pred-dir "$EXTRA_PRED_DIR" \
  --out-pred-dir "$EXTRA_TEMP_PRED_DIR" \
  --out-meta "$EXTRA_SUMMARY_DIR/extra_temperature_meta.csv" \
  --calib-frac "${EXTRA_TEMPSCALE_CALIB_FRAC:-0.2}" \
  --seed "${EXTRA_SEED:-4242}"
python scripts_py/summarize_stage1.py \
  --pred-dir "$EXTRA_TEMP_PRED_DIR" \
  --out-csv "$EXTRA_SUMMARY_DIR/extra_temperature_metrics.csv"
python scripts_py/stage2_boundary_metrics.py \
  --pred-dir "$EXTRA_TEMP_PRED_DIR" \
  --out-csv "$EXTRA_SUMMARY_DIR/extra_temperature_boundary_metrics.csv" \
  --out-md "$EXTRA_SUMMARY_DIR/extra_temperature_boundary_report.md"
python scripts_py/formal_report.py \
  --metrics-csv "$EXTRA_SUMMARY_DIR/extra_temperature_metrics.csv" \
  --boundary-csv "$EXTRA_SUMMARY_DIR/extra_temperature_boundary_metrics.csv" \
  --out-md "$EXTRA_SUMMARY_DIR/extra_temperature_report.md"

# Score-space post-hoc calibration over all non-FP methods by default.
python scripts_py/posthoc_score_calibrators.py \
  --pred-dir "$EXTRA_PRED_DIR" \
  --out-pred-dir "$EXTRA_POSTHOC_PRED_DIR" \
  --out-meta "$EXTRA_POSTHOC_SUMMARY_DIR/extra_posthoc_score_meta.csv" \
  --base-methods "$EXTRA_POSTHOC_BASE_METHODS" \
  --calibrators "$EXTRA_POSTHOC_CALIBRATORS" \
  --calib-frac "$POSTHOC_CALIB_FRAC" \
  --seed "$POSTHOC_SEED"
python scripts_py/summarize_stage1.py \
  --pred-dir "$EXTRA_POSTHOC_PRED_DIR" \
  --out-csv "$EXTRA_POSTHOC_SUMMARY_DIR/extra_posthoc_score_metrics.csv"
python scripts_py/posthoc_direct_boundary_metrics.py \
  --posthoc-pred-dir "$EXTRA_POSTHOC_PRED_DIR" \
  --formal-pred-dir "$EXTRA_PRED_DIR" \
  --out-csv "$EXTRA_POSTHOC_SUMMARY_DIR/extra_posthoc_score_boundary_metrics.csv" \
  --out-md "$EXTRA_POSTHOC_SUMMARY_DIR/extra_posthoc_score_boundary_report.md" \
  --calib-frac "$POSTHOC_CALIB_FRAC" \
  --seed "$POSTHOC_SEED"
python scripts_py/formal_report.py \
  --metrics-csv "$EXTRA_POSTHOC_SUMMARY_DIR/extra_posthoc_score_metrics.csv" \
  --boundary-csv "$EXTRA_POSTHOC_SUMMARY_DIR/extra_posthoc_score_boundary_metrics.csv" \
  --out-md "$EXTRA_POSTHOC_SUMMARY_DIR/extra_posthoc_score_report.md"

echo "[extra_temperature_posthoc_done]"
echo "  temperature: $EXTRA_SUMMARY_DIR/extra_temperature_report.md"
echo "  posthoc:     $EXTRA_POSTHOC_SUMMARY_DIR/extra_posthoc_score_report.md"
echo "  posthoc boundary: $EXTRA_POSTHOC_SUMMARY_DIR/extra_posthoc_score_boundary_report.md"
