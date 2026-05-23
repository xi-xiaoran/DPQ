#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

EXTRA_MODELS="${EXTRA_MODELS:-qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03}"
EXTRA_DATASETS="${EXTRA_DATASETS:-arc_easy boolq piqa hellaswag openbookqa commonsenseqa}"
CLEAN_QUANT_AFTER_EVAL="${CLEAN_QUANT_AFTER_EVAL:-1}"
CLEAR_HF_CACHE_AFTER_MODEL="${CLEAR_HF_CACHE_AFTER_MODEL:-1}"

bash scripts/112_extra_prepare_datasets.sh

for MODEL in $EXTRA_MODELS; do
  echo "[extra_all_next_model] $MODEL"
  FORMAL_MODEL_TAG="$MODEL" \
  EXTRA_DATASETS="$EXTRA_DATASETS" \
  CLEAN_QUANT_AFTER_EVAL="$CLEAN_QUANT_AFTER_EVAL" \
  CLEAR_HF_CACHE_AFTER_MODEL="$CLEAR_HF_CACHE_AFTER_MODEL" \
  bash scripts/113_extra_run_one_model_streaming.sh
  bash scripts/115_extra_datasets_summarize.sh || true
done

echo "[extra_all_done]"
bash scripts/115_extra_datasets_summarize.sh
