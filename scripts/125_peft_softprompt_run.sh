#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/env_autodl.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

ROOT="${PEFT_SOFTPROMPT_ROOT:-outputs/formal_ext_peft_softprompt}"
MODELS="${PEFT_SOFTPROMPT_MODELS:-qwen25_7b mistral7b_v03}"
DATASETS="${PEFT_SOFTPROMPT_DATASETS:-arc_challenge commonsenseqa}"
LOAD_MODE="${PEFT_SOFTPROMPT_LOAD_MODE:-bnb4}"
BASE_METHOD="${PEFT_SOFTPROMPT_BASE_METHOD:-bnb_nf4}"
SOFT_LEN="${PEFT_SOFTPROMPT_LEN:-256}"
EPOCHS="${PEFT_SOFTPROMPT_EPOCHS:-3}"
STEPS="${PEFT_SOFTPROMPT_TRAIN_STEPS:-0}"
LR="${PEFT_SOFTPROMPT_LR:-1e-5}"
MAX_CALIB="${PEFT_SOFTPROMPT_MAX_CALIB_EXAMPLES:-128}"
MAX_EXAMPLES="${PEFT_SOFTPROMPT_MAX_EXAMPLES:-1000}"
MAX_LENGTH="${PEFT_SOFTPROMPT_MAX_LENGTH:-1536}"
SEED="${PEFT_SOFTPROMPT_SEED:-4242}"

mkdir -p "$ROOT"

echo "[peft_softprompt_start] root=$ROOT models=$MODELS datasets=$DATASETS load_mode=$LOAD_MODE soft_len=$SOFT_LEN epochs=$EPOCHS steps=$STEPS lr=$LR"
df -h "${DPQ_DISK_CHECK_PATH:-.}" 2>/dev/null || true
du -sh .hf_cache 2>/dev/null || true
du -sh "$ROOT" 2>/dev/null || true

model_id_for() {
  case "$1" in
    qwen25_7b) echo "Qwen/Qwen2.5-7B-Instruct" ;;
    llama31_8b_instruct) echo "meta-llama/Llama-3.1-8B-Instruct" ;;
    mistral7b_v03) echo "mistralai/Mistral-7B-Instruct-v0.3" ;;
    *) echo "[error] unknown model tag: $1" >&2; return 1 ;;
  esac
}

min_gb_for() {
  case "$1" in
    qwen25_7b) echo "12" ;;
    llama31_8b_instruct) echo "12" ;;
    mistral7b_v03) echo "12" ;;
    *) echo "1" ;;
  esac
}

eval_file_for() {
  case "$1" in
    arc_challenge) echo "data/formal/eval_arc_challenge.jsonl" ;;
    squad2_answerability) echo "data/formal/eval_squad2_answerability.jsonl" ;;
    truthfulqa) echo "data/formal/eval_truthfulqa.jsonl" ;;
    commonsenseqa) echo "data/formal/eval_commonsenseqa.jsonl" ;;
    arc_easy) echo "data/formal/eval_arc_easy.jsonl" ;;
    boolq) echo "data/formal/eval_boolq.jsonl" ;;
    piqa) echo "data/formal/eval_piqa.jsonl" ;;
    hellaswag) echo "data/formal/eval_hellaswag.jsonl" ;;
    openbookqa) echo "data/formal/eval_openbookqa.jsonl" ;;
    *) echo "[error] unknown dataset: $1" >&2; return 1 ;;
  esac
}

for M in $MODELS; do
  MID=$(model_id_for "$M")
  MIN_GB=$(min_gb_for "$M")
  echo "[peft_softprompt_next_model] $M => $MID"
  python scripts_py/hf_snapshot_retry.py --repo-id "$MID" --cache-dir .hf_cache/hub --min-safetensors-gb "$MIN_GB" --retries 20 --max-workers 1 || true
  for D in $DATASETS; do
    EVAL_FILE=$(eval_file_for "$D")
    if [[ ! -s "$EVAL_FILE" ]]; then
      echo "[peft_softprompt_missing_eval_file] $EVAL_FILE" >&2
      exit 1
    fi
    python scripts_py/peft_softprompt_manual.py \
      --model-id "$MID" \
      --model-tag "$M" \
      --load-mode "$LOAD_MODE" \
      --base-method "$BASE_METHOD" \
      --dataset-name "$D" \
      --eval-file "$EVAL_FILE" \
      --out-dir "$ROOT/predictions" \
      --calib-frac 0.2 \
      --seed "$SEED" \
      --soft-len "$SOFT_LEN" \
      --train-epochs "$EPOCHS" \
      --train-steps "$STEPS" \
      --lr "$LR" \
      --batch-size 1 \
      --max-length "$MAX_LENGTH" \
      --max-examples "$MAX_EXAMPLES" \
      --max-calib-examples "$MAX_CALIB" \
      --skip-existing
    PEFT_SOFTPROMPT_ROOT="$ROOT" bash scripts/126_peft_softprompt_summarize.sh || true
  done
  python - <<'PY'
import gc, torch
try:
    torch.cuda.empty_cache()
except Exception:
    pass
gc.collect()
PY
  df -h "${DPQ_DISK_CHECK_PATH:-.}" 2>/dev/null || true
done

echo "[peft_softprompt_done] $ROOT"
