#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

# Full Cartesian extension runner:
#   8 formal models × 5 data-selection baseline methods × 3 datasets = 120 eval triples
# plus FP copies/evals for reference metrics.
#
# Disk-conscious behavior:
# - Do NOT pre-build calibration sets for all models at once. The one-model runner
#   will build the missing manifest for the current model only.
# - After each model finishes, optionally clear HF hub/datasets cache so a 50G
#   AutoDL disk does not accumulate multiple large FP model snapshots.
# - Durable artifacts are predictions/summaries/calibration JSONL files, not HF cache.

DATASELECT_MODELS="${DATASELECT_MODELS:-qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03}"
CLEAR_HF_CACHE_AFTER_MODEL="${CLEAR_HF_CACHE_AFTER_MODEL:-1}"
HF_FALLBACK_CACHE="${HF_FALLBACK_CACHE:-$HOME/.cache/huggingface}"

mkdir -p logs

echo "[dataselect_full_cartesian_start] models=$DATASELECT_MODELS"
echo "[disk_safe] per-model calibration build; CLEAR_HF_CACHE_AFTER_MODEL=$CLEAR_HF_CACHE_AFTER_MODEL"
echo "[disk_before_full]"
df -h . || true
du -sh "$HF_HOME" outputs/formal_ext_dataselect data/formal_dataselect_calibs 2>/dev/null || true

for MODEL_TAG in $DATASELECT_MODELS; do
  echo "[step_model_start] $MODEL_TAG"
  FORMAL_MODEL_TAG="$MODEL_TAG" bash scripts/92_formal_dataselect_run_one_model_streaming.sh 2>&1 | tee "logs/dataselect_${MODEL_TAG}_$(date +%Y%m%d_%H%M%S).log"
  echo "[step_model_done] $MODEL_TAG"
  bash scripts/94_formal_dataselect_summarize.sh || true
  du -sh outputs/formal_ext_dataselect data/formal_dataselect_calibs "$HF_HOME" 2>/dev/null || true

  if [ "$CLEAR_HF_CACHE_AFTER_MODEL" = "1" ]; then
    echo "[clear_hf_cache_after_model] model=$MODEL_TAG HF_HOME=$HF_HOME"
    # Keep the HF_HOME directory itself and possible token/config files, but remove
    # bulky hub/datasets caches and incomplete/lock files.
    find "$HF_HOME" "$HF_FALLBACK_CACHE" -type f -name "*.incomplete" -print -delete 2>/dev/null || true
    find "$HF_HOME" "$HF_FALLBACK_CACHE" -type f -name "*.lock" -print -delete 2>/dev/null || true
    rm -rf "$HF_HOME/hub" "$HF_HOME/datasets" "$HF_HOME/transformers" 2>/dev/null || true
    find "$HF_FALLBACK_CACHE" -maxdepth 2 \( -name hub -o -name datasets -o -name transformers \) -prune -exec rm -rf {} \; 2>/dev/null || true
    mkdir -p "$HF_HOME"
    echo "[disk_after_hf_cache_clear]"
    df -h . || true
    du -sh "$HF_HOME" outputs/formal_ext_dataselect data/formal_dataselect_calibs 2>/dev/null || true
  fi
done

echo "[dataselect_full_cartesian_done]"
bash scripts/94_formal_dataselect_summarize.sh
