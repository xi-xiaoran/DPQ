#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
AWQ_ROOT="${AWQ_ROOT:-outputs/formal_ext_awq_oldcore}"
TS=$(date +%Y%m%d_%H%M%S)
BUNDLE_BASE="${BUNDLE_BASE:-outputs/bundles}"
mkdir -p "$BUNDLE_BASE"
OUT="$BUNDLE_BASE/dpq_awq_oldcore_summary_${TS}.tar.gz"
tar -czf "$OUT" "$AWQ_ROOT/summary" "$AWQ_ROOT/predictions" 2>/dev/null || tar -czf "$OUT" "$AWQ_ROOT/summary"
ls -lh "$OUT"
echo "$OUT"
