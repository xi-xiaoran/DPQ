#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
cd "$PROJECT_ROOT"

OUT_DIR="outputs/formal_ext_posthoc/summary"
SANITY_DIR="outputs/formal_ext_posthoc/sanity_checks"
mkdir -p "$OUT_DIR"

python scripts_py/posthoc_aggregate_report.py \
  --metrics-csv "$OUT_DIR/posthoc_score_metrics.csv" \
  --boundary-csv "$OUT_DIR/posthoc_score_boundary_metrics.csv" \
  --boundary-debug-csv "$OUT_DIR/posthoc_score_boundary_metrics.debug.csv" \
  --squad2-breakdown-csv "$OUT_DIR/posthoc_score_squad2_breakdown.csv" \
  --sanity-family-csv "$SANITY_DIR/posthoc_sanity_family_summary.csv" \
  --sanity-flags-csv "$SANITY_DIR/posthoc_sanity_flags.csv" \
  --sanity-boundary-flags-csv "$SANITY_DIR/posthoc_sanity_boundary_flags.csv" \
  --out-dir "$OUT_DIR/posthoc_aggregate"

printf '\n[done] Post-hoc aggregate report generated under %s\n' "$OUT_DIR/posthoc_aggregate"
printf '[main] %s\n' "$OUT_DIR/posthoc_aggregate/posthoc_aggregate_report.md"
