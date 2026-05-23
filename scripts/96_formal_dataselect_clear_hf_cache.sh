#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh
HF_FALLBACK_CACHE="${HF_FALLBACK_CACHE:-$HOME/.cache/huggingface}"

echo "[clear_hf_cache_start] HF_HOME=$HF_HOME"
echo "[disk_before]"
df -h . || true
du -sh "$HF_HOME" "$HF_FALLBACK_CACHE" outputs/formal_ext_dataselect data/formal_dataselect_calibs 2>/dev/null || true

find "$HF_HOME" "$HF_FALLBACK_CACHE" -type f -name "*.incomplete" -print -delete 2>/dev/null || true
find "$HF_HOME" "$HF_FALLBACK_CACHE" -type f -name "*.lock" -print -delete 2>/dev/null || true
rm -rf "$HF_HOME/hub" "$HF_HOME/datasets" "$HF_HOME/transformers" 2>/dev/null || true
find "$HF_FALLBACK_CACHE" -maxdepth 2 \( -name hub -o -name datasets -o -name transformers \) -prune -exec rm -rf {} \; 2>/dev/null || true
mkdir -p "$HF_HOME"

echo "[disk_after]"
df -h . || true
du -sh "$HF_HOME" "$HF_FALLBACK_CACHE" outputs/formal_ext_dataselect data/formal_dataselect_calibs 2>/dev/null || true
echo "[clear_hf_cache_done] durable artifacts preserved: outputs/formal_ext_dataselect and data/formal_dataselect_calibs"
