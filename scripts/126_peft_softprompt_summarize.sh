#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
ROOT="${PEFT_SOFTPROMPT_ROOT:-outputs/formal_ext_peft_softprompt}"
python scripts_py/peft_softprompt_report.py --root "$ROOT"
