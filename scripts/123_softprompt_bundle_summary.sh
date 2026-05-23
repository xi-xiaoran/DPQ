#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SOFTPROMPT_ROOT="${SOFTPROMPT_ROOT:-outputs/formal_ext_softprompt_zo}"
BUNDLE_BASE="${BUNDLE_BASE:-outputs/bundles}"
mkdir -p "$BUNDLE_BASE"
BUNDLE="$BUNDLE_BASE/dpq_softprompt_representative_summary_$(date +%Y%m%d_%H%M%S).tar.gz"
tar -czf "$BUNDLE"   "$SOFTPROMPT_ROOT/summary"   2>/dev/null || true
ls -lh "$BUNDLE"
