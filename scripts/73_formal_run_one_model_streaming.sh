#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

# Disk-conscious runner for the main old-core pre-quantization matrix.
# It quantizes one calibration recipe, evaluates all old-core datasets, and then
# optionally removes the quantized checkpoint while preserving predictions.
FORMAL_MODEL_TAG="${FORMAL_MODEL_TAG:-}"
if [ -z "$FORMAL_MODEL_TAG" ]; then
  echo "[missing] Set FORMAL_MODEL_TAG, e.g. qwen25_7b / llama31_8b_instruct" >&2
  exit 2
fi

FORMAL_DATASETS="${FORMAL_DATASETS:-squad2_answerability truthfulqa arc_challenge}"
FORMAL_DATA_DIR="${FORMAL_DATA_DIR:-data/formal}"
FORMAL_CALIB_OUT_DIR="${FORMAL_CALIB_OUT_DIR:-data/formal_ablation_calibs}"
FORMAL_QUANT_DIR="${FORMAL_QUANT_DIR:-outputs/formal/quantized}"
FORMAL_PRED_DIR="${FORMAL_PRED_DIR:-outputs/formal/predictions}"
FORMAL_SUMMARY_DIR="${FORMAL_SUMMARY_DIR:-outputs/formal/summary}"
FORMAL_MAX_EXAMPLES="${FORMAL_MAX_EXAMPLES:-1000}"
FORMAL_MAX_CALIB_EXAMPLES="${FORMAL_MAX_CALIB_EXAMPLES:-}"  # optional override; default uses per-method manifest calib_size
CLEAN_QUANT_AFTER_EVAL="${CLEAN_QUANT_AFTER_EVAL:-1}"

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
MANIFEST="$FORMAL_CALIB_OUT_DIR/$MODEL_TAG/manifest.jsonl"
mkdir -p "$FORMAL_QUANT_DIR" "$FORMAL_PRED_DIR" "$FORMAL_SUMMARY_DIR" logs

if [ ! -f "$FORMAL_DATA_DIR/eval_squad2_answerability.jsonl" ]; then
  echo "[missing_formal_data] running scripts/71_formal_prepare_data.sh"
  bash scripts/71_formal_prepare_data.sh
fi
if [ ! -f "$MANIFEST" ]; then
  echo "[missing_formal_calib_manifest] building calibration sets for $MODEL_TAG"
  FORMAL_MODELS="$MODEL_TAG" bash scripts/72_formal_build_calibrations.sh
fi
if [ ! -f "$MANIFEST" ]; then
  echo "[still_missing_manifest] $MANIFEST" >&2
  exit 2
fi

pred_file () { echo "$FORMAL_PRED_DIR/$MODEL_TAG/$1/$2.jsonl"; }
method_complete () {
  local METHOD="$1" DATASET
  for DATASET in $FORMAL_DATASETS; do
    [ -s "$(pred_file "$METHOD" "$DATASET")" ] || return 1
  done
  return 0
}
run_eval () {
  local MODEL_REF="$1" LOAD_MODE="$2" METHOD="$3" DATASET="$4"
  local OUT_FILE; OUT_FILE="$(pred_file "$METHOD" "$DATASET")"
  if [ -s "$OUT_FILE" ]; then echo "[skip_existing_eval] $OUT_FILE"; return 0; fi
  python scripts_py/run_eval_mc.py \
    --model-id "$MODEL_REF" \
    --model-tag "$MODEL_TAG" \
    --load-mode "$LOAD_MODE" \
    --method-name "$METHOD" \
    --dataset-name "$DATASET" \
    --eval-file "$FORMAL_DATA_DIR/eval_${DATASET}.jsonl" \
    --out-dir "$FORMAL_PRED_DIR" \
    --max-examples "$FORMAL_MAX_EXAMPLES" \
    --batch-size 1
}
run_gptq_method () {
  local NAME="$1" CALIB_FILE="$2" CALIB_SIZE="${3:-128}"
  local METHOD="gptq4_$NAME" QDIR="$FORMAL_QUANT_DIR/${MODEL_TAG}_gptq4_${NAME}" DATASET
  local METHOD_MAX_CALIB="${FORMAL_MAX_CALIB_EXAMPLES:-$CALIB_SIZE}"
  if method_complete "$METHOD"; then
    echo "[skip_complete_method] $MODEL_TAG/$METHOD"
    [ "$CLEAN_QUANT_AFTER_EVAL" = "1" ] && rm -rf "$QDIR"
    return 0
  fi
  if [ ! -f "$QDIR/config.json" ]; then
    python scripts_py/quantize_gptq.py \
      --model-id "$MODEL_ID" \
      --model-tag "$MODEL_TAG" \
      --calib-name "$NAME" \
      --calib-file "$CALIB_FILE" \
      --out-dir "$FORMAL_QUANT_DIR" \
      --bits 4 \
      --seqlen 512 \
      --batch-size 1 \
      --max-calib-examples "$METHOD_MAX_CALIB"
  fi
  for DATASET in $FORMAL_DATASETS; do run_eval "$QDIR" gptq "$METHOD" "$DATASET"; done
  if [ "$CLEAN_QUANT_AFTER_EVAL" = "1" ]; then rm -rf "$QDIR"; fi
}

for DATASET in $FORMAL_DATASETS; do run_eval "$MODEL_ID" fp fp "$DATASET"; done
for DATASET in $FORMAL_DATASETS; do run_eval "$MODEL_ID" bnb4 bnb_nf4 "$DATASET"; done

python - <<PY | while IFS=$'\t' read -r NAME CALIB_FILE CALIB_SIZE; do
import json
from pathlib import Path
for line in Path('$MANIFEST').read_text(encoding='utf-8').splitlines():
    if line.strip():
        r=json.loads(line)
        print(f"{r['name']}\t{r['calib_file']}\t{int(r.get('calib_size', 128))}")
PY
  [ -f "$CALIB_FILE" ] || { echo "[missing_calib_file] $CALIB_FILE" >&2; exit 2; }
  run_gptq_method "$NAME" "$CALIB_FILE" "$CALIB_SIZE"
done

bash scripts/75_formal_summarize.sh
