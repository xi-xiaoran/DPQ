#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

MODEL_TAG="${FORMAL_MODEL_TAG:-qwen25_05b}"
FORMAL_DATASETS="${FORMAL_DATASETS:-arc_challenge squad2_answerability truthfulqa}"
FORMAL_DATA_DIR="${FORMAL_DATA_DIR:-data/formal}"
FORMAL_QUANT_DIR="${FORMAL_QUANT_DIR:-outputs/formal/quantized}"
POSTHOC_OUT_DIR="${POSTHOC_OUT_DIR:-outputs/formal_ext_posthoc}"
POSTHOC_SOFTPROMPT_PRED_DIR="${POSTHOC_SOFTPROMPT_PRED_DIR:-$POSTHOC_OUT_DIR/predictions_softprompt}"
SOFTPROMPT_BASE_METHODS="${SOFTPROMPT_BASE_METHODS:-gptq4_wikitext gptq4_random_qa gptq4_dpq_v2safe_s128_r75}"
SOFTPROMPT_STEPS="${SOFTPROMPT_STEPS:-80}"
SOFTPROMPT_LEN="${SOFTPROMPT_LEN:-8}"
SOFTPROMPT_LR="${SOFTPROMPT_LR:-0.05}"
SOFTPROMPT_MAX_CALIB_EXAMPLES="${SOFTPROMPT_MAX_CALIB_EXAMPLES:-256}"
SOFTPROMPT_MAX_LENGTH="${SOFTPROMPT_MAX_LENGTH:-1536}"
POSTHOC_CALIB_FRAC="${POSTHOC_CALIB_FRAC:-0.2}"
POSTHOC_SEED="${POSTHOC_SEED:-4242}"
CLEAR_HF_CACHE_AFTER_SOFTPROMPT_MODEL="${CLEAR_HF_CACHE_AFTER_SOFTPROMPT_MODEL:-1}"

model_id_for_tag () {
  case "$1" in
    qwen25_05b) echo "Qwen/Qwen2.5-0.5B-Instruct" ;;
    qwen25_1p5b) echo "Qwen/Qwen2.5-1.5B-Instruct" ;;
    qwen25_3b) echo "Qwen/Qwen2.5-3B-Instruct" ;;
    qwen25_7b) echo "Qwen/Qwen2.5-7B-Instruct" ;;
    mistral7b_v03) echo "mistralai/Mistral-7B-Instruct-v0.3" ;;
    llama32_1b_instruct) echo "meta-llama/Llama-3.2-1B-Instruct" ;;
    llama32_3b_instruct) echo "meta-llama/Llama-3.2-3B-Instruct" ;;
    llama31_8b_instruct) echo "meta-llama/Llama-3.1-8B-Instruct" ;;
    *) echo "[unknown_model_tag] $1" >&2; exit 2 ;;
  esac
}

qpath_for_method () {
  local MODEL="$1"
  local METHOD="$2"
  echo "$FORMAL_QUANT_DIR/${MODEL}_${METHOD}"
}

mkdir -p "$POSTHOC_SOFTPROMPT_PRED_DIR"
for METHOD in $SOFTPROMPT_BASE_METHODS; do
  QPATH="$(qpath_for_method "$MODEL_TAG" "$METHOD")"
  if [ ! -f "$QPATH/config.json" ]; then
    echo "[missing_quantized_for_softprompt] $QPATH/config.json" >&2
    echo "True soft-prompt post-calibration needs the quantized checkpoint. Re-run or restore formal quantized checkpoint for $MODEL_TAG/$METHOD first." >&2
    exit 3
  fi
  for DATASET in $FORMAL_DATASETS; do
    EVAL_FILE="$FORMAL_DATA_DIR/eval_${DATASET}.jsonl"
    OUT_FILE="$POSTHOC_SOFTPROMPT_PRED_DIR/$MODEL_TAG/${METHOD}_softprompt/${DATASET}.jsonl"
    if [ -f "$OUT_FILE" ]; then
      echo "[skip_existing_softprompt] $OUT_FILE"
      continue
    fi
    echo "[softprompt_posthoc] model=$MODEL_TAG method=$METHOD dataset=$DATASET"
    python scripts_py/softprompt_postcalib_mc.py \
      --model-id "$QPATH" \
      --model-tag "$MODEL_TAG" \
      --load-mode gptq \
      --base-method "$METHOD" \
      --dataset-name "$DATASET" \
      --eval-file "$EVAL_FILE" \
      --out-dir "$POSTHOC_SOFTPROMPT_PRED_DIR" \
      --calib-frac "$POSTHOC_CALIB_FRAC" \
      --seed "$POSTHOC_SEED" \
      --soft-len "$SOFTPROMPT_LEN" \
      --train-steps "$SOFTPROMPT_STEPS" \
      --lr "$SOFTPROMPT_LR" \
      --batch-size 1 \
      --max-length "$SOFTPROMPT_MAX_LENGTH" \
      --max-calib-examples "$SOFTPROMPT_MAX_CALIB_EXAMPLES"
  done
done

if [ "$CLEAR_HF_CACHE_AFTER_SOFTPROMPT_MODEL" = "1" ]; then
  rm -rf .hf_cache/hub .hf_cache/datasets .hf_cache/transformers 2>/dev/null || true
  find .hf_cache -type f -name "*.incomplete" -delete 2>/dev/null || true
  find .hf_cache -type f -name "*.lock" -delete 2>/dev/null || true
fi

echo "[softprompt_one_model_done] $MODEL_TAG"
