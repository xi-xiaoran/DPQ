#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f scripts/env_autodl.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/env_autodl.sh
fi

python scripts_py/final_unified_summary.py \
  --formal-summary-dir outputs/formal/summary \
  --dataselect-summary-dir outputs/formal_ext_dataselect/summary \
  --component-summary-dir outputs/formal_ext_components/summary \
  --out-dir outputs/final_unified_summary

echo "[final_summary_done] outputs/final_unified_summary"
find outputs/final_unified_summary -maxdepth 1 -type f | sort
