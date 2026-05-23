#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

SOFTPROMPT_MODELS="${SOFTPROMPT_MODELS:-qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03}"
for M in $SOFTPROMPT_MODELS; do
  echo "========== [softprompt_model] $M =========="
  FORMAL_MODEL_TAG="$M" bash scripts/106_formal_softprompt_one_model_streaming.sh
done

echo "[softprompt_all_done]"
