#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
POSTHOC_SUMMARY_DIR="${POSTHOC_SUMMARY_DIR:-outputs/formal_ext_posthoc/summary}"
BUNDLE_BASE="${BUNDLE_BASE:-outputs/bundles}"
BUNDLE_ROOT="$BUNDLE_BASE/dpq_posthoc_summary_bundle"
ARCHIVE="$BUNDLE_BASE/dpq_posthoc_summary_$(date +%Y%m%d_%H%M%S).tar.gz"
rm -rf "$BUNDLE_ROOT"
mkdir -p "$BUNDLE_ROOT"
rsync -a "$POSTHOC_SUMMARY_DIR/" "$BUNDLE_ROOT/summary/"
tar -czf "$ARCHIVE" -C "$BUNDLE_BASE" "$(basename "$BUNDLE_ROOT")"
ls -lh "$BUNDLE_BASE"/dpq_posthoc_summary_*.tar.gz | tail -5
