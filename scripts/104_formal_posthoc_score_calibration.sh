#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

FORMAL_PRED_DIR="${FORMAL_PRED_DIR:-outputs/formal/predictions}"
POSTHOC_OUT_DIR="${POSTHOC_OUT_DIR:-outputs/formal_ext_posthoc}"
POSTHOC_SCORE_PRED_DIR="${POSTHOC_SCORE_PRED_DIR:-$POSTHOC_OUT_DIR/predictions_score_calibrated}"
POSTHOC_SUMMARY_DIR="${POSTHOC_SUMMARY_DIR:-$POSTHOC_OUT_DIR/summary}"
POSTHOC_BASE_METHODS="${POSTHOC_BASE_METHODS:-gptq4_wikitext,gptq4_random_qa,gptq4_dpq_v2safe_s128_r75}"
POSTHOC_SCORE_CALIBRATORS="${POSTHOC_SCORE_CALIBRATORS:-vector,matrix,dirichlet,isotonic,adaptive_temp,option_bias}"
POSTHOC_CALIB_FRAC="${POSTHOC_CALIB_FRAC:-0.2}"
POSTHOC_SEED="${POSTHOC_SEED:-4242}"

mkdir -p "$POSTHOC_SUMMARY_DIR"
python scripts_py/posthoc_score_calibrators.py \
  --pred-dir "$FORMAL_PRED_DIR" \
  --out-pred-dir "$POSTHOC_SCORE_PRED_DIR" \
  --out-meta "$POSTHOC_SUMMARY_DIR/posthoc_score_meta.csv" \
  --base-methods "$POSTHOC_BASE_METHODS" \
  --calibrators "$POSTHOC_SCORE_CALIBRATORS" \
  --calib-frac "$POSTHOC_CALIB_FRAC" \
  --seed "$POSTHOC_SEED"

echo "[posthoc_score_done] $POSTHOC_SCORE_PRED_DIR"
