#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

# Build the main paper calibration recipes: generic anchors, task-random QA,
# DPQ ratio/size sweep, boundary-only, and boundary-random.  All DPQ selections
# come from training-split candidate pools plus FP candidate scores, not from
# evaluation JSONL files.
FORMAL_MODELS="${FORMAL_MODELS:-qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03}"
FORMAL_CALIB_OUT_DIR="${FORMAL_CALIB_OUT_DIR:-data/formal_ablation_calibs}"
FORMAL_DATA_DIR="${FORMAL_DATA_DIR:-data/formal}"
FORMAL_BOUNDARY_CANDIDATE_DIR="${FORMAL_BOUNDARY_CANDIDATE_DIR:-data/formal_boundary_candidates}"
FORMAL_BOUNDARY_PRED_DIR="${FORMAL_BOUNDARY_PRED_DIR:-outputs/formal/boundary_candidate_preds}"
FORMAL_SELECTION_DATASETS="${FORMAL_SELECTION_DATASETS:-stage2_arc_train_boundary,stage2_squad_train_boundary}"
FORMAL_ANCHOR_SIZE="${FORMAL_ANCHOR_SIZE:-256}"
FORMAL_CALIB_SEED="${FORMAL_CALIB_SEED:-4242}"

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

mkdir -p "$FORMAL_CALIB_OUT_DIR" "$FORMAL_BOUNDARY_PRED_DIR" logs

if [ ! -f "$FORMAL_BOUNDARY_CANDIDATE_DIR/eval_stage2_arc_train_boundary.jsonl" ] || [ ! -f "$FORMAL_BOUNDARY_CANDIDATE_DIR/eval_stage2_squad_train_boundary.jsonl" ]; then
  echo "[missing_training_candidate_pools] running scripts/71_formal_prepare_data.sh"
  bash scripts/71_formal_prepare_data.sh
fi

# Build global anchors once. These are training/generic anchors, never eval rows.
python scripts_py/build_dpq_calibs.py \
  --mode global \
  --candidate-dir "$FORMAL_BOUNDARY_CANDIDATE_DIR" \
  --out-dir "$FORMAL_CALIB_OUT_DIR" \
  --anchor-dir "$FORMAL_DATA_DIR" \
  --datasets "$FORMAL_SELECTION_DATASETS" \
  --anchor-size "$FORMAL_ANCHOR_SIZE" \
  --seed "$FORMAL_CALIB_SEED"

for MODEL_TAG in $FORMAL_MODELS; do
  MODEL_ID="$(model_id_for_tag "$MODEL_TAG")"
  echo "[formal_calib_model] $MODEL_TAG => $MODEL_ID"

  for DATASET in stage2_arc_train_boundary stage2_squad_train_boundary; do
    OUT_FILE="$FORMAL_BOUNDARY_PRED_DIR/$MODEL_TAG/fp/${DATASET}.jsonl"
    if [ -s "$OUT_FILE" ]; then
      echo "[skip_existing_boundary_pred] $OUT_FILE"
    else
      echo "[score_training_candidates] model=$MODEL_TAG dataset=$DATASET"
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

  python scripts_py/build_dpq_calibs.py \
    --mode model \
    --candidate-dir "$FORMAL_BOUNDARY_CANDIDATE_DIR" \
    --pred-dir "$FORMAL_BOUNDARY_PRED_DIR" \
    --out-dir "$FORMAL_CALIB_OUT_DIR" \
    --anchor-dir "$FORMAL_DATA_DIR" \
    --model-tag "$MODEL_TAG" \
    --datasets "$FORMAL_SELECTION_DATASETS" \
    --anchor-size "$FORMAL_ANCHOR_SIZE" \
    --seed "$FORMAL_CALIB_SEED"

done

echo "[formal_calibrations_done] $FORMAL_CALIB_OUT_DIR"
find "$FORMAL_CALIB_OUT_DIR" -maxdepth 2 -type f | sort | sed -n '1,200p'
