#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

EXTRA_DATA_DIR="${EXTRA_DATA_DIR:-data/formal}"
EXTRA_DATASETS="${EXTRA_DATASETS:-arc_easy boolq piqa hellaswag openbookqa commonsenseqa}"
EXTRA_EVAL_SIZE="${EXTRA_EVAL_SIZE:-1000}"
EXTRA_SEED="${EXTRA_SEED:-42}"

python scripts_py/prepare_extra_datasets.py \
  --out-dir "$EXTRA_DATA_DIR" \
  --datasets "$EXTRA_DATASETS" \
  --eval-size "$EXTRA_EVAL_SIZE" \
  --seed "$EXTRA_SEED"

echo "[extra_prepare_done] dir=$EXTRA_DATA_DIR datasets=$EXTRA_DATASETS"
