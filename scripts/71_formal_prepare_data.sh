#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

# Prepare deterministic old-core evaluation JSONL files and separate
# training-split candidate pools for calibration selection. Evaluation examples
# are never used to construct DPQ calibration strings.
# Paper convention: candidate-pool construction uses seed 2027; calibration
# recipe construction uses seed 4242 in scripts/72_formal_build_calibrations.sh.
FORMAL_DATA_SEED="${FORMAL_DATA_SEED:-2027}"
python scripts_py/prepare_formal_datasets.py \
  --out-dir "${FORMAL_DATA_DIR:-data/formal}" \
  --candidate-dir "${FORMAL_BOUNDARY_CANDIDATE_DIR:-data/formal_boundary_candidates}" \
  --datasets "${FORMAL_DATASETS_CSV:-arc_challenge,squad2_answerability,truthfulqa}" \
  --eval-size "${FORMAL_MAX_EXAMPLES:-1000}" \
  --candidate-size "${FORMAL_CANDIDATE_SIZE:-512}" \
  --seed "$FORMAL_DATA_SEED"
