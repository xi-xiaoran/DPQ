#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/env_autodl.sh 2>/dev/null || true

AWQ_ROOT="${AWQ_ROOT:-outputs/formal_ext_awq_oldcore}"
AWQ_MODELS="${AWQ_MODELS:-qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03}"
AWQ_DATASETS="${AWQ_DATASETS:-arc_challenge squad2_answerability truthfulqa}"
AWQ_METHODS="${AWQ_METHODS:-awq4_wikitext awq4_random_qa awq4_dpq_v2safe_s128_r75 awq4_dpq_v2safe_s128_r50}"
AWQ_BITS="${AWQ_BITS:-4}"
AWQ_GROUP_SIZE="${AWQ_GROUP_SIZE:-128}"
AWQ_SEQLEN="${AWQ_SEQLEN:-512}"
AWQ_MAX_CALIB_EXAMPLES="${AWQ_MAX_CALIB_EXAMPLES:-128}"
AWQ_EVAL_MAX_EXAMPLES="${AWQ_EVAL_MAX_EXAMPLES:-0}"
AWQ_REQUIRED_FREE_GB="${AWQ_REQUIRED_FREE_GB:-25}"
# qwen25_05b has <1 GiB safetensors on HF; use a lower prefetch verification threshold.
CLEAN_AWQ_QUANT_AFTER_EVAL="${CLEAN_AWQ_QUANT_AFTER_EVAL:-1}"
AWQ_HF_MAX_WORKERS="${AWQ_HF_MAX_WORKERS:-1}"
AWQ_SKIP_PREFETCH="${AWQ_SKIP_PREFETCH:-0}"

mkdir -p "$AWQ_ROOT"/predictions "$AWQ_ROOT"/quantized "$AWQ_ROOT"/summary logs

echo "[awq_oldcore_start] root=$AWQ_ROOT models=$AWQ_MODELS datasets=$AWQ_DATASETS methods=$AWQ_METHODS"
df -h "${DPQ_DISK_CHECK_PATH:-.}" 2>/dev/null || df -h .
du -sh .hf_cache 2>/dev/null || true
du -sh "$AWQ_ROOT" 2>/dev/null || true

model_id() {
  case "$1" in
    qwen25_05b) echo "Qwen/Qwen2.5-0.5B-Instruct";;
    qwen25_1p5b) echo "Qwen/Qwen2.5-1.5B-Instruct";;
    qwen25_3b) echo "Qwen/Qwen2.5-3B-Instruct";;
    qwen25_7b) echo "Qwen/Qwen2.5-7B-Instruct";;
    llama32_1b_instruct) echo "meta-llama/Llama-3.2-1B-Instruct";;
    llama32_3b_instruct) echo "meta-llama/Llama-3.2-3B-Instruct";;
    llama31_8b_instruct) echo "meta-llama/Llama-3.1-8B-Instruct";;
    mistral7b_v03) echo "mistralai/Mistral-7B-Instruct-v0.3";;
    *) echo "[unknown_model_tag] $1" >&2; return 1;;
  esac
}

min_gb() {
  case "$1" in
    qwen25_05b) echo "0.5";;
    llama32_1b_instruct) echo "1.0";;
    qwen25_1p5b|llama32_3b_instruct) echo "2.5";;
    qwen25_3b) echo "5.0";;
    qwen25_7b|llama31_8b_instruct|mistral7b_v03) echo "12.0";;
    *) echo "0.5";;
  esac
}

dataset_file() {
  case "$1" in
    arc_challenge) echo "data/formal/eval_arc_challenge.jsonl";;
    squad2_answerability) echo "data/formal/eval_squad2_answerability.jsonl";;
    truthfulqa) echo "data/formal/eval_truthfulqa.jsonl";;
    *) echo "[unknown_dataset] $1" >&2; return 1;;
  esac
}

method_calib_name() {
  case "$1" in
    awq4_wikitext) echo "wikitext";;
    awq4_random_qa) echo "random_qa";;
    awq4_dpq_v2safe_s128_r75) echo "dpq_v2safe_s128_r75";;
    awq4_dpq_v2safe_s128_r50) echo "dpq_v2safe_s128_r50";;
    *) echo "[unknown_awq_method] $1" >&2; return 1;;
  esac
}

method_calib_file() {
  local model="$1"; local method="$2"
  case "$method" in
    awq4_wikitext) echo "data/formal/calib_wikitext.jsonl";;
    awq4_random_qa) echo "data/formal/calib_random_qa.jsonl";;
    awq4_dpq_v2safe_s128_r75) echo "data/formal_ablation_calibs/${model}/calib_dpq_v2safe_s128_r75.jsonl";;
    awq4_dpq_v2safe_s128_r50) echo "data/formal_ablation_calibs/${model}/calib_dpq_v2safe_s128_r50.jsonl";;
    *) echo "[unknown_awq_method] $method" >&2; return 1;;
  esac
}

free_gb() {
  python - <<'PY'
import os, shutil
path = os.environ.get('DPQ_DISK_CHECK_PATH', '.')
print(int(shutil.disk_usage(path).free // (1024**3)))
PY
}

require_space() {
  local free; free=$(free_gb)
  if (( free < AWQ_REQUIRED_FREE_GB )); then
    echo "[awq_space_low] free_gb=$free required=$AWQ_REQUIRED_FREE_GB" >&2
    df -h "${DPQ_DISK_CHECK_PATH:-.}" >&2 || true
    du -sh .hf_cache outputs/* 2>/dev/null | sort -hr | head -30 >&2 || true
    exit 3
  fi
}

validate_qdir() {
  local qdir="$1"
  [[ -d "$qdir" ]] || return 1
  [[ -f "$qdir/config.json" ]] || return 1
  python - "$qdir" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1])
files=list(p.glob('*.safetensors'))
if not files:
    sys.exit(2)
try:
    from safetensors import safe_open
    for f in files:
        with safe_open(str(f), framework='pt', device='cpu') as sf:
            _ = list(sf.keys())[:1]
except Exception as e:
    print(f'[invalid_safetensors] {p} {e}', file=sys.stderr)
    sys.exit(3)
print('[valid_quantized_checkpoint]', p)
PY
}

all_preds_exist() {
  local model="$1"; local method="$2"
  for ds in $AWQ_DATASETS; do
    [[ -s "$AWQ_ROOT/predictions/$model/$method/${ds}.jsonl" ]] || return 1
  done
  return 0
}

# Clean invalid old soft-prompt temps before AWQ to reclaim space.
bash scripts/132_cleanup_softprompt_temp_and_invalid.sh || true

for model in $AWQ_MODELS; do
  mid=$(model_id "$model")
  echo "[awq_next_model] $model => $mid"
  if [[ "$AWQ_SKIP_PREFETCH" != "1" ]]; then
    python scripts_py/awq_hf_snapshot_retry.py --repo-id "$mid" --cache-dir .hf_cache/hub --max-workers "$AWQ_HF_MAX_WORKERS" --min-safetensors-gb "$(min_gb "$model")"
  fi

  for method in $AWQ_METHODS; do
    if all_preds_exist "$model" "$method"; then
      echo "[skip_awq_method_all_preds_exist] model=$model method=$method"
      continue
    fi
    cname=$(method_calib_name "$method")
    cfile=$(method_calib_file "$model" "$method")
    qdir="$AWQ_ROOT/quantized/${model}_awq${AWQ_BITS}_${cname}"
    [[ -f "$cfile" ]] || { echo "[missing_calib_file] $cfile" >&2; exit 2; }

    # Keep only current method's checkpoint at a time to cap disk usage.
    find "$AWQ_ROOT/quantized" -mindepth 1 -maxdepth 1 -type d ! -name "$(basename "$qdir")" -print -exec rm -rf {} + 2>/dev/null || true

    if validate_qdir "$qdir"; then
      echo "[reuse_awq_quantized] $qdir"
    else
      echo "[awq_quantize] model=$model method=$method calib=$cfile qdir=$qdir"
      rm -rf "$qdir"
      require_space
      if ! python scripts_py/quantize_awq_flexible.py \
          --model-id "$mid" --model-tag "$model" --calib-name "$cname" --calib-file "$cfile" \
          --out-dir "$AWQ_ROOT/quantized" --bits "$AWQ_BITS" --group-size "$AWQ_GROUP_SIZE" \
          --seqlen "$AWQ_SEQLEN" --batch-size 1 --max-calib-examples "$AWQ_MAX_CALIB_EXAMPLES"; then
        echo "[awq_quantize_failed_cleanup] $qdir" >&2
        rm -rf "$qdir"
        exit 4
      fi
      validate_qdir "$qdir" || { echo "[awq_quantized_validation_failed] $qdir" >&2; rm -rf "$qdir"; exit 5; }
    fi

    for ds in $AWQ_DATASETS; do
      pred="$AWQ_ROOT/predictions/$model/$method/${ds}.jsonl"
      if [[ -s "$pred" ]]; then
        echo "[skip_existing_awq_eval] $pred"
        continue
      fi
      efile=$(dataset_file "$ds")
      echo "[eval_awq_oldcore] model=$model method=$method dataset=$ds"
      python scripts_py/eval_awq_mc.py \
        --model-id "$qdir" --model-tag "$model" --load-mode awq --method "$method" \
        --dataset-name "$ds" --eval-file "$efile" --out-dir "$AWQ_ROOT/predictions" \
        --batch-size 1 --max-length 2048 --max-examples "$AWQ_EVAL_MAX_EXAMPLES" --skip-existing
    done

    AWQ_ROOT="$AWQ_ROOT" AWQ_MODELS="$AWQ_MODELS" AWQ_DATASETS="$AWQ_DATASETS" AWQ_METHODS="$AWQ_METHODS" \
      bash scripts/129_awq_oldcore_summarize.sh >/tmp/awq_oldcore_summary.log 2>&1 || true

    if [[ "$CLEAN_AWQ_QUANT_AFTER_EVAL" == "1" ]]; then
      echo "[cleanup_awq_quantized] $qdir"
      rm -rf "$qdir"
    fi
    df -h "${DPQ_DISK_CHECK_PATH:-.}" 2>/dev/null || true
    du -sh "$AWQ_ROOT" 2>/dev/null || true
  done

  # Optional aggressive model-cache cleanup if the user wants to trade download time for disk.
  if [[ "${CLEAR_HF_CACHE_AFTER_MODEL:-0}" == "1" ]]; then
    echo "[clear_hf_cache_after_model] $model"
    rm -rf .hf_cache/hub/models--$(echo "$mid" | sed 's#/#--#g') 2>/dev/null || true
  fi
done

AWQ_ROOT="$AWQ_ROOT" AWQ_MODELS="$AWQ_MODELS" AWQ_DATASETS="$AWQ_DATASETS" AWQ_METHODS="$AWQ_METHODS" \
  bash scripts/129_awq_oldcore_summarize.sh

echo "[awq_oldcore_done] root=$AWQ_ROOT"
find "$AWQ_ROOT/summary" -maxdepth 1 -type f | sort
