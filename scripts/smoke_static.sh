#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -m compileall -q dpq scripts_py
python scripts_py/prepare_formal_datasets.py --help >/dev/null
python scripts_py/build_dpq_calibs.py --help >/dev/null
python scripts_py/dataselect_inventory.py --help >/dev/null
python scripts_py/component_inventory.py --help >/dev/null
python scripts_py/extra_inventory.py --help >/dev/null
echo "[smoke_static_ok]"
