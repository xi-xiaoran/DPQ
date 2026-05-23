#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
TS="$(date +%Y%m%d_%H%M%S)"
BUNDLE_BASE="${BUNDLE_BASE:-outputs/bundles}"
mkdir -p "$BUNDLE_BASE"
OUT="$BUNDLE_BASE/dpq_extra_dataset_summary_${TS}.tar.gz"
tar -czf "$OUT"   outputs/formal_ext_datasets/summary   outputs/formal_ext_datasets/summary_posthoc 2>/dev/null ||   tar -czf "$OUT" outputs/formal_ext_datasets/summary
ls -lh "$OUT"
echo "[upload_this] $OUT"
