#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh
FORMAL_MODELS="${FORMAL_MODELS:-qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03}"
for M in $FORMAL_MODELS; do
  echo "========== [formal_model] $M =========="
  FORMAL_MODEL_TAG="$M" bash scripts/73_formal_run_one_model_streaming.sh
done
