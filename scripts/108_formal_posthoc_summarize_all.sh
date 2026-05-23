#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

POSTHOC_OUT_DIR="${POSTHOC_OUT_DIR:-outputs/formal_ext_posthoc}"
POSTHOC_SCORE_PRED_DIR="${POSTHOC_SCORE_PRED_DIR:-$POSTHOC_OUT_DIR/predictions_score_calibrated}"
POSTHOC_SOFTPROMPT_PRED_DIR="${POSTHOC_SOFTPROMPT_PRED_DIR:-$POSTHOC_OUT_DIR/predictions_softprompt}"
FORMAL_PRED_DIR="${FORMAL_PRED_DIR:-outputs/formal/predictions}"
POSTHOC_SUMMARY_DIR="${POSTHOC_SUMMARY_DIR:-$POSTHOC_OUT_DIR/summary}"
POSTHOC_BASE_METHODS_SPACE="${POSTHOC_BASE_METHODS_SPACE:-gptq4_wikitext gptq4_random_qa gptq4_dpq_v2safe_s128_r75}"
POSTHOC_SCORE_CALIBRATORS_SPACE="${POSTHOC_SCORE_CALIBRATORS_SPACE:-vector matrix dirichlet isotonic adaptive_temp option_bias}"
mkdir -p "$POSTHOC_SUMMARY_DIR"

if [ -d "$POSTHOC_SCORE_PRED_DIR" ] && find "$POSTHOC_SCORE_PRED_DIR" -type f -name '*.jsonl' | grep -q . ; then
  python scripts_py/summarize_stage1.py --pred-dir "$POSTHOC_SCORE_PRED_DIR" --out-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_metrics.csv"
  python scripts_py/stage1_squad2_breakdown.py --pred-dir "$POSTHOC_SCORE_PRED_DIR" --out-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_squad2_breakdown.csv" --out-md "$POSTHOC_SUMMARY_DIR/posthoc_score_squad2_breakdown.md"
  python scripts_py/posthoc_direct_boundary_metrics.py --posthoc-pred-dir "$POSTHOC_SCORE_PRED_DIR" --formal-pred-dir "$FORMAL_PRED_DIR" --out-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_boundary_metrics.csv" --out-md "$POSTHOC_SUMMARY_DIR/posthoc_score_boundary_report.md"
  python scripts_py/formal_report.py --metrics-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_metrics.csv" --boundary-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_boundary_metrics.csv" --squad2-csv "$POSTHOC_SUMMARY_DIR/posthoc_score_squad2_breakdown.csv" --out-md "$POSTHOC_SUMMARY_DIR/posthoc_score_report.md"
else
  echo "[skip_score_summary_no_jsonl] $POSTHOC_SCORE_PRED_DIR"
fi

if [ -d "$POSTHOC_SOFTPROMPT_PRED_DIR" ] && find "$POSTHOC_SOFTPROMPT_PRED_DIR" -type f -name '*.jsonl' | grep -q . ; then
  python scripts_py/summarize_stage1.py --pred-dir "$POSTHOC_SOFTPROMPT_PRED_DIR" --out-csv "$POSTHOC_SUMMARY_DIR/posthoc_softprompt_metrics.csv"
  python scripts_py/stage1_squad2_breakdown.py --pred-dir "$POSTHOC_SOFTPROMPT_PRED_DIR" --out-csv "$POSTHOC_SUMMARY_DIR/posthoc_softprompt_squad2_breakdown.csv" --out-md "$POSTHOC_SUMMARY_DIR/posthoc_softprompt_squad2_breakdown.md"
  python scripts_py/posthoc_direct_boundary_metrics.py --posthoc-pred-dir "$POSTHOC_SOFTPROMPT_PRED_DIR" --formal-pred-dir "$FORMAL_PRED_DIR" --out-csv "$POSTHOC_SUMMARY_DIR/posthoc_softprompt_boundary_metrics.csv" --out-md "$POSTHOC_SUMMARY_DIR/posthoc_softprompt_boundary_report.md"
  python scripts_py/formal_report.py --metrics-csv "$POSTHOC_SUMMARY_DIR/posthoc_softprompt_metrics.csv" --boundary-csv "$POSTHOC_SUMMARY_DIR/posthoc_softprompt_boundary_metrics.csv" --squad2-csv "$POSTHOC_SUMMARY_DIR/posthoc_softprompt_squad2_breakdown.csv" --out-md "$POSTHOC_SUMMARY_DIR/posthoc_softprompt_report.md"
else
  echo "[skip_softprompt_summary_no_jsonl] $POSTHOC_SOFTPROMPT_PRED_DIR"
fi

python scripts_py/posthoc_inventory.py \
  --score-pred-dir "$POSTHOC_SCORE_PRED_DIR" \
  --softprompt-pred-dir "$POSTHOC_SOFTPROMPT_PRED_DIR" \
  --out-dir "$POSTHOC_SUMMARY_DIR" \
  --base-methods "$POSTHOC_BASE_METHODS_SPACE" \
  --score-calibrators "$POSTHOC_SCORE_CALIBRATORS_SPACE"

echo "[posthoc_summary_done] $POSTHOC_SUMMARY_DIR"
find "$POSTHOC_SUMMARY_DIR" -maxdepth 1 -type f | sort
