# Doubt-Preserving Quantization (DPQ)

This repository contains anonymized code for the paper project **Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models**.

DPQ is a pre-quantization calibration-data selection framework. It changes the calibration strings used by GPTQ/AWQ-style post-training quantization, but does not modify the quantizer kernel or add inference-time overhead.

## Representative result

The figure below illustrates the SQuAD2 answerability preservation result from the paper. It reports the ECDF area to the full-precision answerability distribution; lower values indicate closer preservation of full-precision behavior.

![SQuAD2 answerability ECDF area to full precision](assets/squad2_ecdf_area_to_fp_bars.png)

## Anonymous review note

This repository is prepared for anonymous peer review. It intentionally excludes model weights, datasets, Hugging Face caches, quantized checkpoints, prediction JSONL files, raw outputs, and private credentials. Please obtain public model checkpoints and benchmark datasets from their official sources and follow their corresponding licenses or terms of use.

## What is included

- `dpq/`: reusable IO, metric, and model-scoring utilities.
- `scripts_py/`: Python scripts for data preparation, quantization, evaluation, summaries, post-hoc calibration, soft-prompt checks, AWQ extension, and SQuAD2 distribution diagnostics.
- `scripts/`: shell wrappers used for staged experiment execution.
- `docs/DATA_SCHEMA.md`: expected JSONL schemas and directory conventions.
- `docs/REPRODUCTION.md`: suggested staged reproduction workflow.
- `assets/`: lightweight figures used in the README.

## Environment

A typical AutoDL/Linux setup:

```bash
cd doubt_preserving_quantization
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
source scripts/env_autodl.sh
```

For AutoDL environments that cannot access Hugging Face directly, set a mirror endpoint before running:

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="$PWD/.hf_cache"
```

If using gated Llama checkpoints, configure a Hugging Face token outside the repository, for example in `~/.dpq_private_env.sh`:

```bash
export HF_TOKEN="<your_hf_token>"
export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
```

Then load it before running experiments:

```bash
source ~/.dpq_private_env.sh
```

Do not commit tokens, `.env` files, caches, quantized checkpoints, prediction JSONL files, or result outputs.

## Minimal workflow

Prepare or place evaluation files following `docs/DATA_SCHEMA.md`, then run representative stages:

```bash
source scripts/env_autodl.sh
bash scripts/71_formal_prepare_data.sh
FORMAL_MODELS=qwen25_7b bash scripts/72_formal_build_calibrations.sh
FORMAL_MODEL_TAG=qwen25_7b bash scripts/73_formal_run_one_model_streaming.sh
bash scripts/75_formal_summarize.sh

# Full-paper aggregate summaries, after all formal/extra/post-hoc/AWQ stages finish:
# bash scripts/119_final_all_results_summary.sh
# bash scripts/120_final_derived_analysis_tables.sh
```

The full paper run is organized as staged shell wrappers in `scripts/`. The most relevant entry points are data preparation, calibration construction, per-model quantization/evaluation, summary generation, post-hoc analysis, AWQ extension, and SQuAD2 distribution diagnostic scripts. See `docs/REPRODUCTION.md` for a compact staged guide.

## Split and seed discipline

The old-core evaluation files under `data/formal/eval_*.jsonl` are evaluation-only. DPQ calibration files are built from training-split candidate pools under `data/formal_boundary_candidates/` plus full-precision candidate scores. The `eval_` prefix inside `data/formal_boundary_candidates/` is retained only for compatibility with the shared evaluator interface; those files are training-split candidate pools, not evaluation splits.

By default, candidate-pool construction uses `FORMAL_DATA_SEED=2027`, while calibration recipe construction uses `FORMAL_CALIB_SEED=4242`. GPTQ runners read each method's `calib_size` from the manifest, so the s64/s128/s256 size ablations use their intended calibration budgets unless an explicit override such as `FORMAL_MAX_CALIB_EXAMPLES` is set.

## Static checks without downloading models

For a quick reviewer-side sanity check that does not download large models or datasets:

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
bash scripts/smoke_static.sh
bash scripts/smoke_calib_builder_toy.sh

# Equivalent individual commands:
python -m compileall dpq scripts_py
python scripts_py/prepare_formal_datasets.py --help
python scripts_py/build_dpq_calibs.py --help
python scripts_py/dataselect_inventory.py --help
python scripts_py/component_inventory.py --help
python scripts_py/extra_inventory.py --help
```

## Safety and disk hygiene

Large artifacts are deliberately ignored by `.gitignore`. During large runs, keep `CLEAN_QUANT_AFTER_EVAL=1` to remove quantized checkpoints after predictions are written. Keep only compact CSV/markdown summaries when sharing results.

## License

This anonymized review repository is released under the MIT License. The copyright holder is written as "Anonymous Authors" for double-blind review and can be replaced after de-anonymization.
