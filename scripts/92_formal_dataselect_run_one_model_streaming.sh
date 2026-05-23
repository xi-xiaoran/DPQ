#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

# Disk-conscious runner for one model over the five data-selection baselines.
# It quantizes one method, evaluates all datasets, then optionally deletes the
# GPTQ checkpoint. Predictions/summaries are preserved under outputs/formal_ext_dataselect.
#
# Example:
#   FORMAL_MODEL_TAG=qwen25_05b bash scripts/92_formal_dataselect_run_one_model_streaming.sh
#   FORMAL_MODEL_TAG=llama31_8b_instruct bash scripts/92_formal_dataselect_run_one_model_streaming.sh

FORMAL_MODEL_TAG="${FORMAL_MODEL_TAG:-${DATASELECT_MODEL_TAG:-}}"
if [ -z "$FORMAL_MODEL_TAG" ]; then
  echo "[missing] Set FORMAL_MODEL_TAG, e.g. qwen25_05b / qwen25_7b / llama31_8b_instruct" >&2
  exit 2
fi

FORMAL_DATASETS="${FORMAL_DATASETS:-squad2_answerability truthfulqa arc_challenge}"
FORMAL_DATA_DIR="${FORMAL_DATA_DIR:-data/formal}"
DATASELECT_CALIB_DIR="${DATASELECT_CALIB_DIR:-data/formal_dataselect_calibs}"
DATASELECT_QUANT_DIR="${DATASELECT_QUANT_DIR:-outputs/formal_ext_dataselect/quantized}"
DATASELECT_PRED_DIR="${DATASELECT_PRED_DIR:-outputs/formal_ext_dataselect/predictions}"
DATASELECT_SUMMARY_DIR="${DATASELECT_SUMMARY_DIR:-outputs/formal_ext_dataselect/summary}"
FORMAL_MAX_EXAMPLES="${FORMAL_MAX_EXAMPLES:-1000}"
DATASELECT_MAX_CALIB_EXAMPLES="${DATASELECT_MAX_CALIB_EXAMPLES:-}"  # optional override; default uses per-method manifest calib_size
CLEAN_QUANT_AFTER_EVAL="${CLEAN_QUANT_AFTER_EVAL:-1}"
COPY_EXISTING_FP="${COPY_EXISTING_FP:-1}"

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
MANIFEST="$DATASELECT_CALIB_DIR/$MODEL_TAG/manifest.jsonl"

mkdir -p "$DATASELECT_QUANT_DIR" "$DATASELECT_PRED_DIR" "$DATASELECT_SUMMARY_DIR" logs

echo "[dataselect_streaming_start] model=$MODEL_TAG id=$MODEL_ID"
echo "[disk_before]"
df -h . || true
du -sh .hf_cache data/formal "$DATASELECT_CALIB_DIR" "$DATASELECT_QUANT_DIR" "$DATASELECT_PRED_DIR" "$DATASELECT_SUMMARY_DIR" 2>/dev/null || true

if [ ! -f "$FORMAL_DATA_DIR/eval_squad2_answerability.jsonl" ]; then
  echo "[missing_formal_data] running scripts/71_formal_prepare_data.sh"
  bash scripts/71_formal_prepare_data.sh
fi

if [ ! -f "$MANIFEST" ]; then
  echo "[missing_dataselect_manifest] building calibration sets for $MODEL_TAG"
  DATASELECT_MODELS="$MODEL_TAG" bash scripts/91_formal_dataselect_build_calibrations.sh
fi
if [ ! -f "$MANIFEST" ]; then
  echo "[still_missing_manifest] $MANIFEST" >&2
  exit 2
fi

pred_file () {
  local METHOD="$1"
  local DATASET="$2"
  echo "$DATASELECT_PRED_DIR/$MODEL_TAG/$METHOD/${DATASET}.jsonl"
}

method_complete () {
  local METHOD="$1"
  local DATASET
  for DATASET in $FORMAL_DATASETS; do
    if [ ! -s "$(pred_file "$METHOD" "$DATASET")" ]; then
      return 1
    fi
  done
  return 0
}

copy_or_eval_fp () {
  local DATASET="$1"
  local OUT_FILE
  OUT_FILE="$(pred_file fp "$DATASET")"
  if [ -s "$OUT_FILE" ]; then
    echo "[skip_existing_fp] $OUT_FILE"
    return 0
  fi
  local SRC="outputs/formal/predictions/$MODEL_TAG/fp/${DATASET}.jsonl"
  if [ "$COPY_EXISTING_FP" = "1" ] && [ -s "$SRC" ]; then
    mkdir -p "$(dirname "$OUT_FILE")"
    cp "$SRC" "$OUT_FILE"
    echo "[copied_existing_fp] $SRC -> $OUT_FILE"
    return 0
  fi
  echo "[eval_fp] model=$MODEL_TAG dataset=$DATASET"
  python scripts_py/run_eval_mc.py \
    --model-id "$MODEL_ID" \
    --model-tag "$MODEL_TAG" \
    --load-mode fp \
    --method-name fp \
    --dataset-name "$DATASET" \
    --eval-file "$FORMAL_DATA_DIR/eval_${DATASET}.jsonl" \
    --out-dir "$DATASELECT_PRED_DIR" \
    --max-examples "$FORMAL_MAX_EXAMPLES" \
    --batch-size 1
}

run_eval () {
  local MODEL_REF="$1"
  local LOAD_MODE="$2"
  local METHOD="$3"
  local DATASET="$4"
  local OUT_FILE
  OUT_FILE="$(pred_file "$METHOD" "$DATASET")"
  if [ -s "$OUT_FILE" ]; then
    echo "[skip_existing_eval] $OUT_FILE"
    return 0
  fi
  echo "[eval_dataselect] model=$MODEL_TAG method=$METHOD dataset=$DATASET load=$LOAD_MODE"
  python scripts_py/run_eval_mc.py \
    --model-id "$MODEL_REF" \
    --model-tag "$MODEL_TAG" \
    --load-mode "$LOAD_MODE" \
    --method-name "$METHOD" \
    --dataset-name "$DATASET" \
    --eval-file "$FORMAL_DATA_DIR/eval_${DATASET}.jsonl" \
    --out-dir "$DATASELECT_PRED_DIR" \
    --max-examples "$FORMAL_MAX_EXAMPLES" \
    --batch-size 1
}

run_gptq_method () {
  local NAME="$1"
  local CALIB_FILE="$2"
  local CALIB_SIZE="${3:-128}"
  local METHOD="gptq4_${NAME}"
  local QDIR="$DATASELECT_QUANT_DIR/${MODEL_TAG}_${METHOD}"
  local DATASET
  local METHOD_MAX_CALIB="${DATASELECT_MAX_CALIB_EXAMPLES:-$CALIB_SIZE}"

  if method_complete "$METHOD"; then
    echo "[skip_complete_method] $MODEL_TAG/$METHOD"
    if [ "$CLEAN_QUANT_AFTER_EVAL" = "1" ] && [ -d "$QDIR" ]; then
      echo "[cleanup_existing_quant_after_complete] $QDIR"
      rm -rf "$QDIR"
    fi
    return 0
  fi

  if [ ! -f "$QDIR/config.json" ]; then
    echo "[quantize_dataselect] model=$MODEL_TAG method=$METHOD calib=$CALIB_FILE"
    python scripts_py/quantize_gptq.py \
      --model-id "$MODEL_ID" \
      --model-tag "$MODEL_TAG" \
      --calib-name "$NAME" \
      --calib-file "$CALIB_FILE" \
      --out-dir "$DATASELECT_QUANT_DIR" \
      --bits 4 \
      --seqlen 512 \
      --batch-size 1 \
      --max-calib-examples "$METHOD_MAX_CALIB"
  else
    echo "[reuse_existing_quantized] $QDIR"
  fi

  for DATASET in $FORMAL_DATASETS; do
    run_eval "$QDIR" gptq "$METHOD" "$DATASET"
  done

  if [ "$CLEAN_QUANT_AFTER_EVAL" = "1" ]; then
    echo "[cleanup_quantized_checkpoint] $QDIR"
    rm -rf "$QDIR"
    df -h . || true
  fi
}

for DATASET in $FORMAL_DATASETS; do
  copy_or_eval_fp "$DATASET"
done

python - <<PY | while IFS=$'\t' read -r NAME CALIB_FILE CALIB_SIZE; do
import json
from pathlib import Path
manifest = Path('$MANIFEST')
for line in manifest.read_text(encoding='utf-8').splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    print(f"{r['name']}\t{r['calib_file']}\t{int(r.get('calib_size', 128))}")
PY
  if [ ! -f "$CALIB_FILE" ]; then
    echo "[missing_calib_file] $CALIB_FILE" >&2
    exit 2
  fi
  run_gptq_method "$NAME" "$CALIB_FILE" "$CALIB_SIZE"
done

bash scripts/94_formal_dataselect_summarize.sh

echo "[dataselect_streaming_done] model=$MODEL_TAG"
echo "[disk_after]"
df -h . || true
du -sh "$DATASELECT_QUANT_DIR" "$DATASELECT_PRED_DIR" "$DATASELECT_SUMMARY_DIR" 2>/dev/null || true
