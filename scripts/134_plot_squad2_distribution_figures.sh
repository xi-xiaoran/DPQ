#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/env_autodl.sh 2>/dev/null || true

OUT_DIR="${SQUAD2_DIST_OUT_DIR:-outputs/final_distribution_analysis}"
FIG_DIR="${SQUAD2_DIST_FIG_DIR:-outputs/final_distribution_analysis/figures_by_method}"
MODELS_DEFAULT="qwen25_7b llama31_8b_instruct mistral7b_v03"
MODELS="${SQUAD2_DIST_MODELS:-$MODELS_DEFAULT}"

python scripts_py/plot_squad2_distribution_figures.py \
  --data-csv "$OUT_DIR/squad2_distribution_data.csv" \
  --coverage-csv "$OUT_DIR/squad2_distribution_coverage.csv" \
  --out-dir "$FIG_DIR" \
  --models $MODELS \
  --also-plot-overview

find "$FIG_DIR" -maxdepth 1 -type f \( -name "*.pdf" -o -name "*.png" \) | sort | wc -l
cat "$FIG_DIR/README_FIGURES.md"
echo "[plot_done] $FIG_DIR"
