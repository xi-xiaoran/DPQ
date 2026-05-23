#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

# Full Cartesian component-ablation runner:
#   8 formal models × 5 new methods × 3 datasets = 120 newly run eval triples.
# The margin-only ablation is reused from existing gptq4_uncertainty_only_s128
# and is not requantized.

COMPONENT_MODELS="${COMPONENT_MODELS:-qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03}"
CLEAR_HF_CACHE_AFTER_MODEL="${CLEAR_HF_CACHE_AFTER_MODEL:-1}"
HF_FALLBACK_CACHE="${HF_FALLBACK_CACHE:-$HOME/.cache/huggingface}"

mkdir -p logs

echo "[component_full_cartesian_start] models=$COMPONENT_MODELS"
echo "[component_matrix] 8 models x 5 new methods x 3 datasets = 120 eval triples"
echo "[reuse] gptq4_uncertainty_only_s128 from dataselect is reused as margin-only; not rerun."
echo "[disk_before_full]"
df -h . || true
du -sh "$HF_HOME" outputs/formal_ext_components data/formal_component_calibs 2>/dev/null || true

for MODEL_TAG in $COMPONENT_MODELS; do
  echo "[step_component_model_start] $MODEL_TAG"
  FORMAL_MODEL_TAG="$MODEL_TAG" bash scripts/99_formal_component_run_one_model_streaming.sh 2>&1 | tee "logs/component_${MODEL_TAG}_$(date +%Y%m%d_%H%M%S).log"
  echo "[step_component_model_done] $MODEL_TAG"
  bash scripts/101_formal_component_summarize.sh || true
  du -sh outputs/formal_ext_components data/formal_component_calibs "$HF_HOME" 2>/dev/null || true

  if [ "$CLEAR_HF_CACHE_AFTER_MODEL" = "1" ]; then
    echo "[clear_hf_cache_after_component_model] model=$MODEL_TAG HF_HOME=$HF_HOME"
    find "$HF_HOME" "$HF_FALLBACK_CACHE" -type f -name "*.incomplete" -print -delete 2>/dev/null || true
    find "$HF_HOME" "$HF_FALLBACK_CACHE" -type f -name "*.lock" -print -delete 2>/dev/null || true
    rm -rf "$HF_HOME/hub" "$HF_HOME/datasets" "$HF_HOME/transformers" 2>/dev/null || true
    find "$HF_FALLBACK_CACHE" -maxdepth 2 \( -name hub -o -name datasets -o -name transformers \) -prune -exec rm -rf {} \; 2>/dev/null || true
    mkdir -p "$HF_HOME"
    echo "[disk_after_hf_cache_clear]"
    df -h . || true
    du -sh "$HF_HOME" outputs/formal_ext_components data/formal_component_calibs 2>/dev/null || true
  fi
done

echo "[component_full_cartesian_done]"
bash scripts/101_formal_component_summarize.sh
