#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/env_autodl.sh 2>/dev/null || true

MODELS_DEFAULT="qwen25_7b llama31_8b_instruct mistral7b_v03"
MODELS="${SQUAD2_DIST_MODELS:-$MODELS_DEFAULT}"
OUT_DIR="${SQUAD2_DIST_OUT_DIR:-outputs/final_distribution_analysis}"

python scripts_py/extract_squad2_distribution_data.py \
  --project-root . \
  --out-dir "$OUT_DIR" \
  --dataset squad2_answerability \
  --models $MODELS

cat "$OUT_DIR/README_EXTRACTED_DATA.md" | sed -n '1,160p'
echo "[extract_done] $OUT_DIR"
