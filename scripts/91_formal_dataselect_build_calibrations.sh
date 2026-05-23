#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

# Build five pre-quantization data-selection baselines:
#   c4_s128, task_balanced_random_s128, uncertainty_only_s128,
#   activation_kcenter_s128, selfcalib_s128.
#
# This script is safe to resume. Existing calibration JSONL files are skipped.
# It writes only under data/formal_dataselect_calibs and feature cache there.

DATASELECT_MODELS="${DATASELECT_MODELS:-qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03}"
DATASELECT_CALIB_SIZE="${DATASELECT_CALIB_SIZE:-128}"
DATASELECT_OUT_DIR="${DATASELECT_OUT_DIR:-data/formal_dataselect_calibs}"
FORMAL_BOUNDARY_CANDIDATE_DIR="${FORMAL_BOUNDARY_CANDIDATE_DIR:-data/formal_boundary_candidates}"
FORMAL_BOUNDARY_PRED_DIR="${FORMAL_BOUNDARY_PRED_DIR:-outputs/formal/boundary_candidate_preds}"
FORMAL_CALIB_SEED="${FORMAL_CALIB_SEED:-4242}"
DATASELECT_DATASETS="${DATASELECT_DATASETS:-stage2_arc_train_boundary,stage2_squad_train_boundary}"
DATASELECT_ACTIVATION_MAX_LENGTH="${DATASELECT_ACTIVATION_MAX_LENGTH:-512}"
DATASELECT_ACTIVATION_BATCH_SIZE="${DATASELECT_ACTIVATION_BATCH_SIZE:-1}"
DATASELECT_SELFCALIB_MAX_NEW_TOKENS="${DATASELECT_SELFCALIB_MAX_NEW_TOKENS:-128}"
DATASELECT_SELFCALIB_TEMPERATURE="${DATASELECT_SELFCALIB_TEMPERATURE:-0.8}"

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

mkdir -p "$DATASELECT_OUT_DIR" logs

echo "[dataselect_build_start] models=$DATASELECT_MODELS size=$DATASELECT_CALIB_SIZE"
echo "[disk_before]"
df -h . || true
du -sh .hf_cache data/formal data/formal_boundary_candidates "$DATASELECT_OUT_DIR" outputs/formal/boundary_candidate_preds 2>/dev/null || true

if [ ! -f "$FORMAL_BOUNDARY_CANDIDATE_DIR/eval_stage2_arc_train_boundary.jsonl" ] || [ ! -f "$FORMAL_BOUNDARY_CANDIDATE_DIR/eval_stage2_squad_train_boundary.jsonl" ]; then
  echo "[missing_boundary_candidates] running scripts/71_formal_prepare_data.sh"
  bash scripts/71_formal_prepare_data.sh
fi

# Build global baselines once: C4 and task-domain balanced random.
python scripts_py/build_dataselect_calibs.py \
  --mode global \
  --candidate-dir "$FORMAL_BOUNDARY_CANDIDATE_DIR" \
  --pred-dir "$FORMAL_BOUNDARY_PRED_DIR" \
  --out-dir "$DATASELECT_OUT_DIR" \
  --datasets "$DATASELECT_DATASETS" \
  --calib-size "$DATASELECT_CALIB_SIZE" \
  --seed "$FORMAL_CALIB_SEED"

for MODEL_TAG in $DATASELECT_MODELS; do
  MODEL_ID="$(model_id_for_tag "$MODEL_TAG")"
  echo "[dataselect_model] $MODEL_TAG => $MODEL_ID"

  # Ensure FP candidate scores exist for model-specific uncertainty selection.
  for DATASET in stage2_arc_train_boundary stage2_squad_train_boundary; do
    OUT_FILE="$FORMAL_BOUNDARY_PRED_DIR/$MODEL_TAG/fp/${DATASET}.jsonl"
    if [ -s "$OUT_FILE" ]; then
      echo "[skip_existing_boundary_pred] $OUT_FILE"
    else
      echo "[score_boundary_candidates] model=$MODEL_TAG dataset=$DATASET"
      python scripts_py/run_eval_mc.py \
        --model-id "$MODEL_ID" \
        --model-tag "$MODEL_TAG" \
        --load-mode fp \
        --method-name fp \
        --dataset-name "$DATASET" \
        --eval-file "$FORMAL_BOUNDARY_CANDIDATE_DIR/eval_${DATASET}.jsonl" \
        --out-dir "$FORMAL_BOUNDARY_PRED_DIR" \
        --batch-size 1
    fi
  done

  python scripts_py/build_dataselect_calibs.py \
    --mode model \
    --candidate-dir "$FORMAL_BOUNDARY_CANDIDATE_DIR" \
    --pred-dir "$FORMAL_BOUNDARY_PRED_DIR" \
    --out-dir "$DATASELECT_OUT_DIR" \
    --model-tag "$MODEL_TAG" \
    --model-id "$MODEL_ID" \
    --datasets "$DATASELECT_DATASETS" \
    --calib-size "$DATASELECT_CALIB_SIZE" \
    --seed "$FORMAL_CALIB_SEED" \
    --activation-max-length "$DATASELECT_ACTIVATION_MAX_LENGTH" \
    --activation-batch-size "$DATASELECT_ACTIVATION_BATCH_SIZE" \
    --selfcalib-max-new-tokens "$DATASELECT_SELFCALIB_MAX_NEW_TOKENS" \
    --selfcalib-temperature "$DATASELECT_SELFCALIB_TEMPERATURE"

  echo "[dataselect_model_done] $MODEL_TAG"
  du -sh "$DATASELECT_OUT_DIR" outputs/formal/boundary_candidate_preds 2>/dev/null || true
done

echo "[dataselect_build_done] $DATASELECT_OUT_DIR"
find "$DATASELECT_OUT_DIR" -maxdepth 2 -type f | sort | sed -n '1,200p'
