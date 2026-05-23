#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

# Representative soft-prompt post-calibration experiment.
# This is intentionally NOT a full Cartesian product. It targets 7B/8B-scale
# models and uncertainty-oriented core datasets to test complementarity:
#   RandomQA -> RandomQA + soft prompt
#   DPQ-r75  -> DPQ-r75  + soft prompt
#
# Default matrix: 3 models × 2 datasets × 2 base GPTQ methods = 12 soft-prompt settings.

SOFTPROMPT_MODELS="${SOFTPROMPT_MODELS:-qwen25_7b llama31_8b_instruct mistral7b_v03}"
SOFTPROMPT_DATASETS="${SOFTPROMPT_DATASETS:-squad2_answerability truthfulqa}"
SOFTPROMPT_BASE_METHODS="${SOFTPROMPT_BASE_METHODS:-gptq4_random_qa gptq4_dpq_v2safe_s128_r75}"

FORMAL_DATA_DIR="${FORMAL_DATA_DIR:-data/formal}"
FORMAL_CALIB_OUT_DIR="${FORMAL_CALIB_OUT_DIR:-data/formal_ablation_calibs}"
FORMAL_PRED_DIR="${FORMAL_PRED_DIR:-outputs/formal/predictions}"
SOFTPROMPT_ROOT="${SOFTPROMPT_ROOT:-outputs/formal_ext_softprompt_zo}"
SOFTPROMPT_QUANT_DIR="${SOFTPROMPT_QUANT_DIR:-$SOFTPROMPT_ROOT/quantized}"
SOFTPROMPT_PRED_DIR="${SOFTPROMPT_PRED_DIR:-$SOFTPROMPT_ROOT/predictions}"
SOFTPROMPT_SUMMARY_DIR="${SOFTPROMPT_SUMMARY_DIR:-$SOFTPROMPT_ROOT/summary}"
SOFTPROMPT_MAX_EXAMPLES="${SOFTPROMPT_MAX_EXAMPLES:-1000}"
SOFTPROMPT_MAX_CALIB_EXAMPLES="${SOFTPROMPT_MAX_CALIB_EXAMPLES:-128}"
SOFTPROMPT_CALIB_FRAC="${SOFTPROMPT_CALIB_FRAC:-0.2}"
SOFTPROMPT_SEED="${SOFTPROMPT_SEED:-4242}"
SOFTPROMPT_LEN="${SOFTPROMPT_LEN:-8}"
SOFTPROMPT_TRAIN_STEPS="${SOFTPROMPT_TRAIN_STEPS:-80}"
SOFTPROMPT_LR="${SOFTPROMPT_LR:-0.01}"
SOFTPROMPT_OPTIMIZER="${SOFTPROMPT_OPTIMIZER:-zo}"
SOFTPROMPT_ZO_SIGMA="${SOFTPROMPT_ZO_SIGMA:-0.05}"
SOFTPROMPT_ZO_DIRECTIONS="${SOFTPROMPT_ZO_DIRECTIONS:-1}"
SOFTPROMPT_METHOD_SUFFIX="${SOFTPROMPT_METHOD_SUFFIX:-_softprompt_zo}"
SOFTPROMPT_MAX_LENGTH="${SOFTPROMPT_MAX_LENGTH:-1536}"
CLEAN_SOFTPROMPT_QUANT_AFTER_METHOD="${CLEAN_SOFTPROMPT_QUANT_AFTER_METHOD:-1}"
PREDOWNLOAD_RETRIES="${PREDOWNLOAD_RETRIES:-20}"
PREDOWNLOAD_SLEEP="${PREDOWNLOAD_SLEEP:-30}"

export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-1800}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-120}"
# Keep the user's endpoint, usually hf-mirror on AutoDL.
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

mkdir -p "$SOFTPROMPT_QUANT_DIR" "$SOFTPROMPT_PRED_DIR" "$SOFTPROMPT_SUMMARY_DIR" logs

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

method_calib_name () {
  case "$1" in
    gptq4_random_qa) echo "random_qa" ;;
    gptq4_wikitext) echo "wikitext" ;;
    gptq4_dpq_v2safe_s128_r75) echo "dpq_v2safe_s128_r75" ;;
    *) echo "[unknown_softprompt_base_method] $1" >&2; exit 2 ;;
  esac
}

method_calib_file () {
  local MODEL_TAG="$1"; local METHOD="$2"
  case "$METHOD" in
    gptq4_random_qa) echo "$FORMAL_DATA_DIR/calib_random_qa.jsonl" ;;
    gptq4_wikitext) echo "$FORMAL_DATA_DIR/calib_wikitext.jsonl" ;;
    gptq4_dpq_v2safe_s128_r75) echo "$FORMAL_CALIB_OUT_DIR/$MODEL_TAG/calib_dpq_v2safe_s128_r75.jsonl" ;;
    *) echo "[unknown_softprompt_base_method] $METHOD" >&2; exit 2 ;;
  esac
}

qdir_for () {
  local MODEL_TAG="$1"; local CALIB_NAME="$2"
  echo "$SOFTPROMPT_QUANT_DIR/${MODEL_TAG}_gptq4_${CALIB_NAME}"
}

validate_quantized_dir () {
  local QDIR="$1"
  if [ ! -f "$QDIR/config.json" ]; then
    return 1
  fi
  if ! find "$QDIR" -maxdepth 1 -name '*.safetensors' | grep -q .; then
    return 1
  fi
  python - "$QDIR" <<'PYSAFETENSORCHECK'
import os, sys
from safetensors import safe_open
qdir = sys.argv[1]
try:
    st_files = [os.path.join(qdir, f) for f in os.listdir(qdir) if f.endswith('.safetensors')]
    if not st_files:
        raise RuntimeError('no safetensors')
    for f in st_files:
        with safe_open(f, framework='pt', device='cpu') as h:
            _ = list(h.keys())[:1]
    print('[quantized_validate_ok]', qdir)
except Exception as e:
    print('[quantized_validate_fail]', qdir, repr(e), file=sys.stderr)
    sys.exit(1)
PYSAFETENSORCHECK
}

cleanup_stale_quantized_dirs () {
  local KEEP_QDIR="$1"
  if [ "${CLEAN_SOFTPROMPT_QUANT_AFTER_METHOD:-1}" != "1" ]; then
    return 0
  fi
  mkdir -p "$SOFTPROMPT_QUANT_DIR"
  for d in "$SOFTPROMPT_QUANT_DIR"/*; do
    [ -d "$d" ] || continue
    if [ "$d" != "$KEEP_QDIR" ]; then
      echo "[cleanup_stale_softprompt_quantized] $d"
      rm -rf "$d"
    fi
  done
}

print_disk_softprompt () {
  echo "[disk_check_softprompt]"
  df -h "${DPQ_DISK_CHECK_PATH:-.}" 2>/dev/null || true
  du -sh "$SOFTPROMPT_ROOT" "$SOFTPROMPT_QUANT_DIR" .hf_cache 2>/dev/null || true
}

soft_out_file () {
  local MODEL_TAG="$1"; local METHOD="$2"; local DATASET="$3"
  echo "$SOFTPROMPT_PRED_DIR/$MODEL_TAG/${METHOD}${SOFTPROMPT_METHOD_SUFFIX}/${DATASET}.jsonl"
}

retry_cmd () {
  local TRIES="$1"; shift
  local i
  for i in $(seq 1 "$TRIES"); do
    echo "[retry_cmd] attempt $i/$TRIES: $*"
    if "$@"; then
      return 0
    fi
    echo "[retry_cmd_failed] attempt $i/$TRIES"
    sleep 20
  done
  echo "[retry_cmd_give_up] $*" >&2
  return 1
}

ensure_formal_data () {
  local miss=0; local D
  for D in $SOFTPROMPT_DATASETS; do
    if [ ! -f "$FORMAL_DATA_DIR/eval_${D}.jsonl" ]; then miss=1; fi
  done
  if [ ! -f "$FORMAL_DATA_DIR/calib_random_qa.jsonl" ]; then miss=1; fi
  if [ "$miss" = "1" ]; then
    echo "[missing_formal_data] running scripts/71_formal_prepare_data.sh"
    bash scripts/71_formal_prepare_data.sh
  fi
}

ensure_model_cache () {
  local MODEL_TAG="$1"
  echo "[predownload_model_cache] $MODEL_TAG endpoint=$HF_ENDPOINT"
  python scripts_py/hf_snapshot_retry.py \
    --repo-id "$MODEL_TAG" \
    --cache-dir .hf_cache/hub \
    --retries "$PREDOWNLOAD_RETRIES" \
    --sleep "$PREDOWNLOAD_SLEEP" \
    --max-workers 1
}

ensure_calibrations () {
  local MODEL_TAG="$1"
  if [ ! -f "$FORMAL_CALIB_OUT_DIR/$MODEL_TAG/calib_dpq_v2safe_s128_r75.jsonl" ]; then
    echo "[missing_dpq_calib] building formal calibrations for $MODEL_TAG"
    FORMAL_MODELS="$MODEL_TAG" bash scripts/72_formal_build_calibrations.sh
  fi
}

ensure_quantized () {
  local MODEL_TAG="$1"; local MODEL_ID="$2"; local METHOD="$3"
  local CALIB_NAME CALIB_FILE QDIR
  CALIB_NAME="$(method_calib_name "$METHOD")"
  CALIB_FILE="$(method_calib_file "$MODEL_TAG" "$METHOD")"
  QDIR="$(qdir_for "$MODEL_TAG" "$CALIB_NAME")"
  if [ ! -f "$CALIB_FILE" ]; then
    echo "[missing_calib_file] $CALIB_FILE" >&2
    exit 2
  fi
  cleanup_stale_quantized_dirs "$QDIR"
  if validate_quantized_dir "$QDIR"; then
    echo "[reuse_softprompt_quantized] $QDIR"
    return 0
  fi
  if [ -e "$QDIR" ]; then
    echo "[remove_incomplete_or_invalid_quantized] $QDIR"
    rm -rf "$QDIR"
  fi
  echo "[softprompt_quantize] model=$MODEL_TAG method=$METHOD calib=$CALIB_FILE qdir=$QDIR"
  local qi
  for qi in 1 2 3; do
    echo "[softprompt_quantize_attempt] $qi/3 qdir=$QDIR"
    print_disk_softprompt
    rm -rf "$QDIR"
    if python scripts_py/quantize_gptq.py \
      --model-id "$MODEL_ID" \
      --model-tag "$MODEL_TAG" \
      --calib-name "$CALIB_NAME" \
      --calib-file "$CALIB_FILE" \
      --out-dir "$SOFTPROMPT_QUANT_DIR" \
      --bits 4 \
      --seqlen 512 \
      --batch-size 1 \
      --max-calib-examples "$SOFTPROMPT_MAX_CALIB_EXAMPLES"; then
        if validate_quantized_dir "$QDIR"; then
          return 0
        fi
        echo "[quantize_output_invalid_after_success] $QDIR" >&2
    fi
    echo "[softprompt_quantize_attempt_failed_cleanup] $QDIR" >&2
    rm -rf "$QDIR"
    sleep 20
  done
  echo "[softprompt_quantize_give_up] $QDIR" >&2
  return 1
}

ensure_base_prediction_if_missing () {
  local MODEL_TAG="$1"; local QDIR="$2"; local METHOD="$3"; local DATASET="$4"
  local OUT_FILE="$FORMAL_PRED_DIR/$MODEL_TAG/$METHOD/${DATASET}.jsonl"
  if [ -s "$OUT_FILE" ]; then
    echo "[base_pred_exists] $OUT_FILE"
    return 0
  fi
  echo "[base_pred_missing_eval_now] $OUT_FILE"
  python scripts_py/run_eval_mc.py \
    --model-id "$QDIR" \
    --model-tag "$MODEL_TAG" \
    --load-mode gptq \
    --method-name "$METHOD" \
    --dataset-name "$DATASET" \
    --eval-file "$FORMAL_DATA_DIR/eval_${DATASET}.jsonl" \
    --out-dir "$FORMAL_PRED_DIR" \
    --max-examples "$SOFTPROMPT_MAX_EXAMPLES" \
    --batch-size 1
}

run_one_softprompt () {
  local MODEL_TAG="$1"; local QDIR="$2"; local METHOD="$3"; local DATASET="$4"
  local OUT_FILE; OUT_FILE="$(soft_out_file "$MODEL_TAG" "$METHOD" "$DATASET")"
  if [ -s "$OUT_FILE" ]; then
    echo "[skip_existing_softprompt] $OUT_FILE"
    return 0
  fi
  echo "[run_softprompt] model=$MODEL_TAG method=$METHOD dataset=$DATASET"
  retry_cmd 2 python scripts_py/softprompt_postcalib_mc.py \
    --model-id "$QDIR" \
    --model-tag "$MODEL_TAG" \
    --load-mode gptq \
    --base-method "$METHOD" \
    --dataset-name "$DATASET" \
    --eval-file "$FORMAL_DATA_DIR/eval_${DATASET}.jsonl" \
    --out-dir "$SOFTPROMPT_PRED_DIR" \
    --calib-frac "$SOFTPROMPT_CALIB_FRAC" \
    --seed "$SOFTPROMPT_SEED" \
    --soft-len "$SOFTPROMPT_LEN" \
    --train-steps "$SOFTPROMPT_TRAIN_STEPS" \
    --lr "$SOFTPROMPT_LR" \
    --optimizer "$SOFTPROMPT_OPTIMIZER" \
    --zo-sigma "$SOFTPROMPT_ZO_SIGMA" \
    --zo-directions "$SOFTPROMPT_ZO_DIRECTIONS" \
    --method-suffix "$SOFTPROMPT_METHOD_SUFFIX" \
    --batch-size 1 \
    --max-length "$SOFTPROMPT_MAX_LENGTH" \
    --max-examples "$SOFTPROMPT_MAX_EXAMPLES" \
    --max-calib-examples "$SOFTPROMPT_MAX_CALIB_EXAMPLES" \
    --skip-existing
}

ensure_formal_data

echo "[softprompt_representative_start] models=$SOFTPROMPT_MODELS datasets=$SOFTPROMPT_DATASETS base_methods=$SOFTPROMPT_BASE_METHODS"
df -h . || true
du -sh .hf_cache "$SOFTPROMPT_ROOT" outputs/formal 2>/dev/null || true

for MODEL_TAG in $SOFTPROMPT_MODELS; do
  MODEL_ID="$(model_id_for_tag "$MODEL_TAG")"
  echo "[softprompt_next_model] $MODEL_TAG => $MODEL_ID"
  ensure_model_cache "$MODEL_TAG"
  ensure_calibrations "$MODEL_TAG"
  for METHOD in $SOFTPROMPT_BASE_METHODS; do
    CALIB_NAME="$(method_calib_name "$METHOD")"
    QDIR="$(qdir_for "$MODEL_TAG" "$CALIB_NAME")"
    ensure_quantized "$MODEL_TAG" "$MODEL_ID" "$METHOD"
    for DATASET in $SOFTPROMPT_DATASETS; do
      ensure_base_prediction_if_missing "$MODEL_TAG" "$QDIR" "$METHOD" "$DATASET"
      run_one_softprompt "$MODEL_TAG" "$QDIR" "$METHOD" "$DATASET"
      bash scripts/122_softprompt_representative_summarize.sh || true
    done
    if [ "$CLEAN_SOFTPROMPT_QUANT_AFTER_METHOD" = "1" ]; then
      echo "[cleanup_softprompt_quantized] $QDIR"
      rm -rf "$QDIR"
    fi
  done
  echo "[softprompt_model_done] $MODEL_TAG"
  df -h . || true
  du -sh .hf_cache "$SOFTPROMPT_ROOT" 2>/dev/null || true
done

bash scripts/122_softprompt_representative_summarize.sh

echo "[softprompt_representative_done]"
