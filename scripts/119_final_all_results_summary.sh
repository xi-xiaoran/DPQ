#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh
python scripts_py/final_all_results_summary.py "$@"
