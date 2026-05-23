#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh

STAMP="$(date +%Y%m%d_%H%M%S)"
BUNDLE_BASE="${BUNDLE_BASE:-outputs/bundles}"
BUNDLE_DIR="$BUNDLE_BASE/dpq_component_summary_bundle_$STAMP"
mkdir -p "$BUNDLE_DIR"
rsync -a outputs/formal_ext_components/summary/ "$BUNDLE_DIR/summary/"
rsync -a logs/ "$BUNDLE_DIR/logs/" --include='component_*.log' --exclude='*' || true
TAR="$BUNDLE_BASE/dpq_component_summary_bundle_$STAMP.tar.gz"
tar -czf "$TAR" -C "$BUNDLE_BASE" "$(basename "$BUNDLE_DIR")"
ls -lh "$TAR"
echo "[upload_this] $TAR"
