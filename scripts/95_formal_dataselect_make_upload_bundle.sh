#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

BUNDLE_BASE="${BUNDLE_BASE:-outputs/bundles}"
BUNDLE_ROOT="${BUNDLE_ROOT:-$BUNDLE_BASE/dpq_dataselect_upload_bundle}"
ARCHIVE="${ARCHIVE:-$BUNDLE_BASE/dpq_dataselect_results_$(date +%Y%m%d_%H%M%S).tar.gz}"
rm -rf "$BUNDLE_ROOT"
mkdir -p "$BUNDLE_ROOT" "$(dirname "$ARCHIVE")"

if [ -d outputs/formal_ext_dataselect/summary ]; then
  mkdir -p "$BUNDLE_ROOT/outputs/formal_ext_dataselect"
  rsync -a outputs/formal_ext_dataselect/summary "$BUNDLE_ROOT/outputs/formal_ext_dataselect/"
fi
if [ -d outputs/formal_ext_dataselect/predictions ]; then
  mkdir -p "$BUNDLE_ROOT/outputs/formal_ext_dataselect"
  rsync -a outputs/formal_ext_dataselect/predictions "$BUNDLE_ROOT/outputs/formal_ext_dataselect/"
fi
if [ -d data/formal_dataselect_calibs ]; then
  mkdir -p "$BUNDLE_ROOT/data"
  # Calibration JSONLs are small and useful for reproducibility/debugging.
  rsync -a --exclude 'feature_cache/*.npy' data/formal_dataselect_calibs "$BUNDLE_ROOT/data/"
fi
if [ -d logs ]; then
  mkdir -p "$BUNDLE_ROOT/logs"
  find logs -maxdepth 1 -type f -name 'dataselect_*.log' -exec cp {} "$BUNDLE_ROOT/logs/" \; || true
fi

tar -czf "$ARCHIVE" -C "$(dirname "$BUNDLE_ROOT")" "$(basename "$BUNDLE_ROOT")"
echo "[bundle_created] $ARCHIVE"
ls -lh "$ARCHIVE"
