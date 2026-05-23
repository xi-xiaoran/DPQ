#!/usr/bin/env bash
set -euo pipefail
cd "${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source scripts/env_autodl.sh
source ~/.dpq_private_env.sh 2>/dev/null || true
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-1800}
export HF_HUB_ETAG_TIMEOUT=${HF_HUB_ETAG_TIMEOUT:-120}

QDIR="outputs/formal_ext_softprompt/quantized/qwen25_7b_gptq4_random_qa"
if [ ! -d "$QDIR" ]; then
  echo "[grad_sanity_rebuild_quantized] missing $QDIR; rebuilding qwen25_7b random_qa GPTQ checkpoint for sanity only"
  python scripts_py/quantize_gptq.py \
    --model-id Qwen/Qwen2.5-7B-Instruct \
    --model-tag qwen25_7b \
    --calib-name random_qa \
    --calib-file data/formal/calib_random_qa.jsonl \
    --out-dir outputs/formal_ext_softprompt/quantized \
    --bits 4 \
    --seqlen 512 \
    --batch-size 1 \
    --max-calib-examples 128
fi

if [ ! -d "$QDIR" ]; then
  echo "[grad_sanity_error] quantized checkpoint still missing after rebuild: $QDIR" >&2
  exit 2
fi

python scripts_py/softprompt_grad_sanity.py \
  --model-id "$QDIR" \
  --load-mode gptq \
  --dataset-name squad2_answerability \
  --eval-file data/formal/eval_squad2_answerability.jsonl \
  --soft-len 8 \
  --steps 3 \
  --max-calib-examples 8 \
  --max-length 1536 \
  --lr 0.05
