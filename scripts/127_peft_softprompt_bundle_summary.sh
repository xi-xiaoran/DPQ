#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="${PEFT_SOFTPROMPT_ROOT:-outputs/formal_ext_peft_softprompt}"
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p outputs/bundles
OUT="outputs/bundles/dpq_peft_softprompt_summary_${STAMP}.tar.gz"
tar -czf "$OUT" "$ROOT/summary" 2>/dev/null || tar -czf "$OUT" "$ROOT"
ls -lh "$OUT"
echo "$OUT"
