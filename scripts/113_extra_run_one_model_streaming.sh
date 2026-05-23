#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

FORMAL_MODEL_TAG="${FORMAL_MODEL_TAG:-${EXTRA_MODEL_TAG:-}}"
if [ -z "$FORMAL_MODEL_TAG" ]; then
  echo "[missing] Set FORMAL_MODEL_TAG, e.g. qwen25_05b / qwen25_7b / llama31_8b_instruct" >&2
  exit 2
fi

EXTRA_DATASETS="${EXTRA_DATASETS:-arc_easy boolq piqa hellaswag openbookqa commonsenseqa}"
EXTRA_DATA_DIR="${EXTRA_DATA_DIR:-data/formal}"
EXTRA_PRED_DIR="${EXTRA_PRED_DIR:-outputs/formal_ext_datasets/predictions}"
EXTRA_QUANT_DIR="${EXTRA_QUANT_DIR:-outputs/formal_ext_datasets/quantized}"
EXTRA_SUMMARY_DIR="${EXTRA_SUMMARY_DIR:-outputs/formal_ext_datasets/summary}"
EXTRA_METHOD_FAMILIES="${EXTRA_METHOD_FAMILIES:-all}"
FORMAL_CALIB_OUT_DIR="${FORMAL_CALIB_OUT_DIR:-data/formal_ablation_calibs}"
DATASELECT_CALIB_DIR="${DATASELECT_CALIB_DIR:-data/formal_dataselect_calibs}"
COMPONENT_CALIB_DIR="${COMPONENT_CALIB_DIR:-data/formal_component_calibs}"
FORMAL_MAX_EXAMPLES="${FORMAL_MAX_EXAMPLES:-1000}"
EXTRA_MAX_CALIB_EXAMPLES="${EXTRA_MAX_CALIB_EXAMPLES:-}"  # optional override; default uses per-method calib_size
CLEAN_QUANT_AFTER_EVAL="${CLEAN_QUANT_AFTER_EVAL:-1}"
CLEAR_HF_CACHE_AFTER_MODEL="${CLEAR_HF_CACHE_AFTER_MODEL:-1}"
CLEAR_HF_CACHE_AFTER_METHOD="${CLEAR_HF_CACHE_AFTER_METHOD:-0}"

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

MODEL_TAG="$FORMAL_MODEL_TAG"
MODEL_ID="$(model_id_for_tag "$MODEL_TAG")"
mkdir -p "$EXTRA_PRED_DIR" "$EXTRA_QUANT_DIR" "$EXTRA_SUMMARY_DIR" logs

echo "[extra_dataset_stream_start] model=$MODEL_TAG datasets=$EXTRA_DATASETS"
df -h . || true
du -sh .hf_cache "$EXTRA_QUANT_DIR" "$EXTRA_PRED_DIR" "$EXTRA_SUMMARY_DIR" 2>/dev/null || true

# Prepare extra eval files if missing.
MISSING_DATA=0
for DATASET in $EXTRA_DATASETS; do
  if [ ! -f "$EXTRA_DATA_DIR/eval_${DATASET}.jsonl" ]; then
    MISSING_DATA=1
  fi
done
if [ "$MISSING_DATA" = "1" ]; then
  echo "[missing_extra_data] running scripts/112_extra_prepare_datasets.sh"
  EXTRA_DATASETS="$EXTRA_DATASETS" EXTRA_DATA_DIR="$EXTRA_DATA_DIR" bash scripts/112_extra_prepare_datasets.sh
fi

# Ensure original formal calibration files and manifests exist. These commands are no-ops if outputs exist.
if [ ! -f "$EXTRA_DATA_DIR/calib_wikitext.jsonl" ] || [ ! -f "$EXTRA_DATA_DIR/calib_random_qa.jsonl" ] || [ ! -f "$FORMAL_CALIB_OUT_DIR/$MODEL_TAG/manifest.jsonl" ]; then
  echo "[missing_formal_calibrations] building main DPQ/generic calibration files for $MODEL_TAG"
  FORMAL_MODELS="$MODEL_TAG" FORMAL_DATA_DIR="$EXTRA_DATA_DIR" FORMAL_CALIB_OUT_DIR="$FORMAL_CALIB_OUT_DIR" bash scripts/72_formal_build_calibrations.sh
fi
if [ ! -f "$DATASELECT_CALIB_DIR/$MODEL_TAG/manifest.jsonl" ]; then
  echo "[missing_dataselect_manifest] building for $MODEL_TAG"
  DATASELECT_MODELS="$MODEL_TAG" bash scripts/91_formal_dataselect_build_calibrations.sh
fi
if [ ! -f "$COMPONENT_CALIB_DIR/$MODEL_TAG/manifest.jsonl" ]; then
  echo "[missing_component_manifest] building for $MODEL_TAG"
  COMPONENT_MODELS="$MODEL_TAG" bash scripts/98_formal_component_build_calibrations.sh
fi

pred_file () {
  local METHOD="$1"; local DATASET="$2"
  echo "$EXTRA_PRED_DIR/$MODEL_TAG/$METHOD/${DATASET}.jsonl"
}
method_complete () {
  local METHOD="$1"; local DATASET
  for DATASET in $EXTRA_DATASETS; do
    if [ ! -s "$(pred_file "$METHOD" "$DATASET")" ]; then
      return 1
    fi
  done
  return 0
}
run_eval () {
  local MODEL_REF="$1"; local LOAD_MODE="$2"; local METHOD="$3"; local DATASET="$4"
  local OUT_FILE; OUT_FILE="$(pred_file "$METHOD" "$DATASET")"
  if [ -s "$OUT_FILE" ]; then
    echo "[skip_existing_extra_eval] $OUT_FILE"
    return 0
  fi
  echo "[eval_extra] model=$MODEL_TAG method=$METHOD dataset=$DATASET load=$LOAD_MODE"
  python scripts_py/run_eval_mc.py \
    --model-id "$MODEL_REF" \
    --model-tag "$MODEL_TAG" \
    --load-mode "$LOAD_MODE" \
    --method-name "$METHOD" \
    --dataset-name "$DATASET" \
    --eval-file "$EXTRA_DATA_DIR/eval_${DATASET}.jsonl" \
    --out-dir "$EXTRA_PRED_DIR" \
    --max-examples "$FORMAL_MAX_EXAMPLES" \
    --batch-size 1
}
run_gptq_method () {
  local METHOD="$1"; local CALIB_NAME="$2"; local CALIB_FILE="$3"; local CALIB_SIZE="${4:-128}"
  local QDIR="$EXTRA_QUANT_DIR/${MODEL_TAG}_${METHOD}"
  local DATASET
  local METHOD_MAX_CALIB="${EXTRA_MAX_CALIB_EXAMPLES:-$CALIB_SIZE}"
  if method_complete "$METHOD"; then
    echo "[skip_complete_extra_method] $MODEL_TAG/$METHOD"
    if [ "$CLEAN_QUANT_AFTER_EVAL" = "1" ] && [ -d "$QDIR" ]; then rm -rf "$QDIR"; fi
    return 0
  fi
  if [ ! -f "$CALIB_FILE" ]; then
    echo "[missing_calib_file] method=$METHOD file=$CALIB_FILE" >&2
    exit 2
  fi
  if [ ! -f "$QDIR/config.json" ]; then
    echo "[quantize_extra] model=$MODEL_TAG method=$METHOD calib=$CALIB_FILE"
    python scripts_py/quantize_gptq.py \
      --model-id "$MODEL_ID" \
      --model-tag "$MODEL_TAG" \
      --calib-name "$CALIB_NAME" \
      --calib-file "$CALIB_FILE" \
      --out-dir "$EXTRA_QUANT_DIR" \
      --bits 4 \
      --seqlen 512 \
      --batch-size 1 \
      --max-calib-examples "$METHOD_MAX_CALIB"
  else
    echo "[reuse_extra_quantized] $QDIR"
  fi
  for DATASET in $EXTRA_DATASETS; do
    run_eval "$QDIR" gptq "$METHOD" "$DATASET"
  done
  if [ "$CLEAN_QUANT_AFTER_EVAL" = "1" ]; then
    echo "[cleanup_extra_quantized_after_eval] $QDIR"
    rm -rf "$QDIR"
  fi
  if [ "$CLEAR_HF_CACHE_AFTER_METHOD" = "1" ]; then
    rm -rf .hf_cache/hub .hf_cache/datasets .hf_cache/transformers
    find .hf_cache -type f -name "*.incomplete" -delete 2>/dev/null || true
    find .hf_cache -type f -name "*.lock" -delete 2>/dev/null || true
  fi
}

PLAN_FILE="logs/extra_method_plan_${MODEL_TAG}.tsv"
python scripts_py/extra_method_plan.py \
  --model-tag "$MODEL_TAG" \
  --formal-calib-dir "$FORMAL_CALIB_OUT_DIR" \
  --dataselect-calib-dir "$DATASELECT_CALIB_DIR" \
  --component-calib-dir "$COMPONENT_CALIB_DIR" \
  --include-families "$EXTRA_METHOD_FAMILIES" > "$PLAN_FILE"

echo "[method_plan] $PLAN_FILE rows=$(wc -l < "$PLAN_FILE")"
cat "$PLAN_FILE"

while IFS=$'\t' read -r METHOD LOAD_MODE CALIB_NAME CALIB_FILE FAMILY CALIB_SIZE; do
  [ -z "$METHOD" ] && continue
  case "$LOAD_MODE" in
    fp) for DATASET in $EXTRA_DATASETS; do run_eval "$MODEL_ID" fp "$METHOD" "$DATASET"; done ;;
    bnb4) for DATASET in $EXTRA_DATASETS; do run_eval "$MODEL_ID" bnb4 "$METHOD" "$DATASET"; done ;;
    gptq) run_gptq_method "$METHOD" "$CALIB_NAME" "$CALIB_FILE" "${CALIB_SIZE:-128}" ;;
    *) echo "[unknown_load_mode] $LOAD_MODE method=$METHOD" >&2; exit 2 ;;
  esac
done < "$PLAN_FILE"

bash scripts/115_extra_datasets_summarize.sh

if [ "$CLEAR_HF_CACHE_AFTER_MODEL" = "1" ]; then
  echo "[clear_hf_cache_after_extra_model]"
  rm -rf .hf_cache/hub .hf_cache/datasets .hf_cache/transformers
  find .hf_cache -type f -name "*.incomplete" -delete 2>/dev/null || true
  find .hf_cache -type f -name "*.lock" -delete 2>/dev/null || true
fi

echo "[extra_dataset_stream_done] model=$MODEL_TAG"
df -h . || true
du -sh .hf_cache "$EXTRA_QUANT_DIR" "$EXTRA_PRED_DIR" "$EXTRA_SUMMARY_DIR" 2>/dev/null || true
