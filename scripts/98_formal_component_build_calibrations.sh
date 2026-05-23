#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

# Build only the missing DPQ component-ablation calibration sets.
# This does not load/download models; it reuses full-precision candidate scores
# from outputs/formal/boundary_candidate_preds.

COMPONENT_MODELS="${COMPONENT_MODELS:-qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03}"
COMPONENT_CALIB_DIR="${COMPONENT_CALIB_DIR:-data/formal_component_calibs}"
COMPONENT_DATASETS_FOR_SELECTION="${COMPONENT_DATASETS_FOR_SELECTION:-stage2_arc_train_boundary,stage2_squad_train_boundary}"
COMPONENT_CALIB_SIZE="${COMPONENT_CALIB_SIZE:-128}"
COMPONENT_SEED="${COMPONENT_SEED:-${FORMAL_CALIB_SEED:-4242}}"

mkdir -p "$COMPONENT_CALIB_DIR"

echo "[component_build_start] models=$COMPONENT_MODELS out=$COMPONENT_CALIB_DIR"
for MODEL_TAG in $COMPONENT_MODELS; do
  echo "[component_build_model] $MODEL_TAG"
  python scripts_py/build_component_ablation_calibs.py \
    --model-tag "$MODEL_TAG" \
    --out-dir "$COMPONENT_CALIB_DIR" \
    --datasets "$COMPONENT_DATASETS_FOR_SELECTION" \
    --calib-size "$COMPONENT_CALIB_SIZE" \
    --seed "$COMPONENT_SEED"
done

echo "[component_build_done] $COMPONENT_CALIB_DIR"
find "$COMPONENT_CALIB_DIR" -maxdepth 2 -type f | sort
