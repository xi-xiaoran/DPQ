#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python scripts_py/posthoc_sanity_checks.py \
  --formal-pred-dir outputs/formal/predictions \
  --posthoc-pred-dir outputs/formal_ext_posthoc/predictions_score_calibrated \
  --meta-csv outputs/formal_ext_posthoc/summary/posthoc_score_meta.csv \
  --boundary-csv outputs/formal_ext_posthoc/summary/posthoc_score_boundary_metrics.csv \
  --out-dir outputs/formal_ext_posthoc/sanity_checks

cat outputs/formal_ext_posthoc/sanity_checks/posthoc_sanity_report.md
