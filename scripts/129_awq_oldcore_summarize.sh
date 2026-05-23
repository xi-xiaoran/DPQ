#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_autodl.sh 2>/dev/null || true
AWQ_ROOT="${AWQ_ROOT:-outputs/formal_ext_awq_oldcore}"
AWQ_MODELS="${AWQ_MODELS:-qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03}"
AWQ_DATASETS="${AWQ_DATASETS:-arc_challenge squad2_answerability truthfulqa}"
AWQ_METHODS="${AWQ_METHODS:-awq4_wikitext awq4_random_qa awq4_dpq_v2safe_s128_r75 awq4_dpq_v2safe_s128_r50}"
python scripts_py/awq_oldcore_report.py --root "$AWQ_ROOT" --models "$AWQ_MODELS" --datasets "$AWQ_DATASETS" --methods "$AWQ_METHODS"
