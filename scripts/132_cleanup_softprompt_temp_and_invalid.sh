#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

printf '[cleanup_softprompt_start] project=%s\n' "$(pwd)"

# The original backprop-through-Marlin soft-prompt run was invalidated by
# gradient sanity checks. Remove it to avoid mixing it with the valid ZO / PEFT soft-prompt summaries.
if [[ -d outputs/formal_ext_softprompt ]]; then
  echo "[remove_invalid_backprop_softprompt] outputs/formal_ext_softprompt"
  rm -rf outputs/formal_ext_softprompt
fi

# Remove only temporary quantized checkpoints under soft-prompt experiment roots.
# Keep predictions and summaries.
for pat in \
  'outputs/formal_ext_softprompt_zo/quantized' \
  'outputs/formal_ext_softprompt_zo_sweep/*/quantized' \
  'outputs/formal_ext_softprompt_zo_final/*/quantized' \
  'outputs/formal_ext_peft_softprompt*/quantized' \
  'outputs/formal_ext_peft_softprompt*/models' \
  'outputs/formal_ext_peft_softprompt*/checkpoints'
do
  while IFS= read -r p; do
    [[ -e "$p" ]] || continue
    echo "[remove_softprompt_temp] $p"
    rm -rf "$p"
  done < <(compgen -G "$pat" || true)
done

# Empty files can be leftovers from interrupted jobs.
find outputs -path '*softprompt*' -type f -size 0 -print -delete 2>/dev/null || true

# Remove harmless locks, but do not remove .incomplete downloads because HF can resume them.
find .hf_cache -type f -name '*.lock' -delete 2>/dev/null || true

echo '[cleanup_softprompt_done]'
df -h "${DPQ_DISK_CHECK_PATH:-.}" 2>/dev/null || df -h .
du -sh outputs/formal_ext_softprompt_zo_final 2>/dev/null || true
du -sh outputs/formal_ext_peft_softprompt_repro_e10 2>/dev/null || true
