#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
try:
    import datasets
    print('[datasets_version_before]', datasets.__version__)
except Exception as e:
    print('[datasets_version_before] not importable:', repr(e))
PY

# HF datasets >=4 disables Hub dataset scripts such as PIQA. Force a legacy version
# using the same Python executable that will run the project scripts.
python -m pip install -U --force-reinstall --no-cache-dir "datasets==3.6.0" "fsspec<=2025.3.0" "huggingface_hub>=0.24.0,<1.0" \
  --extra-index-url https://pypi.org/simple

python - <<'PY'
from packaging import version
import datasets, sys
print('[datasets_version_after]', datasets.__version__)
if version.parse(datasets.__version__) >= version.parse('4.0.0'):
    raise SystemExit('[datasets_version_fix_failed] datasets is still >=4.0. Please check pip/python mismatch: ' + sys.executable)
print('[datasets_version_fix_ok] legacy dataset scripts should be supported')
PY
