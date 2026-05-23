# Reproduction Guide

This document summarizes the staged reproduction workflow for the anonymized DPQ review repository. The repository does not include model weights, benchmark datasets, Hugging Face caches, quantized checkpoints, prediction JSONL files, or raw outputs.

## 1. Environment

```bash
cd doubt_preserving_quantization
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
source scripts/env_autodl.sh
```

Version note: `requirements.txt` pins `datasets<4.0` because several classic benchmark loaders rely on Hugging Face dataset-script support. Quantization libraries can change APIs across releases; if GPTQ/AWQ APIs drift, pinning the exact locally tested versions is recommended before running a full reproduction.

For restricted network environments, the shared environment script defaults to `HF_ENDPOINT=https://hf-mirror.com`. For gated checkpoints, place tokens outside the repository, for example in `~/.dpq_private_env.sh`, and source that file before running.

## 2. Old-core data preparation and main DPQ calibration files

```bash
bash scripts/71_formal_prepare_data.sh
FORMAL_MODELS=qwen25_7b bash scripts/72_formal_build_calibrations.sh
```

`71_formal_prepare_data.sh` writes old-core evaluation files under `data/formal/` and separate training-split candidate pools under `data/formal_boundary_candidates/`. The default candidate-pool seed is `FORMAL_DATA_SEED=2027`. `72_formal_build_calibrations.sh` uses only those training-split candidate pools plus full-precision candidate scores to build the main DPQ calibration recipes; its default calibration seed is `FORMAL_CALIB_SEED=4242`. Evaluation JSONL files are not used for calibration construction. Expected JSONL fields and directory conventions are described in `docs/DATA_SCHEMA.md`.

Optional baseline/component calibration builders:

```bash
bash scripts/91_formal_dataselect_build_calibrations.sh
bash scripts/98_formal_component_build_calibrations.sh
```

## 3. Core GPTQ-style pre-quantization runs

Run the main old-core DPQ matrix for a representative model:

```bash
FORMAL_MODEL_TAG=qwen25_7b bash scripts/73_formal_run_one_model_streaming.sh
```

Run optional data-selection and component baselines:

```bash
FORMAL_MODEL_TAG=qwen25_7b bash scripts/92_formal_dataselect_run_one_model_streaming.sh
FORMAL_MODEL_TAG=qwen25_7b bash scripts/99_formal_component_run_one_model_streaming.sh
```

Run all configured models:

```bash
bash scripts/74_formal_run_all_streaming.sh
bash scripts/93_formal_dataselect_run_all_streaming.sh
bash scripts/100_formal_component_run_all_streaming.sh
```

Summaries:

```bash
bash scripts/75_formal_summarize.sh
bash scripts/94_formal_dataselect_summarize.sh
bash scripts/101_formal_component_summarize.sh
bash scripts/103_formal_final_unified_summary.sh
```

GPTQ runners read `calib_size` from each manifest entry by default. This preserves the s64/s128/s256 size-ablation budgets. Set `FORMAL_MAX_CALIB_EXAMPLES` or `EXTRA_MAX_CALIB_EXAMPLES` only when intentionally overriding those method-specific budgets for debugging.

## 4. Extra-MCQA extension

```bash
bash scripts/112_extra_prepare_datasets.sh
bash scripts/114_extra_run_all_streaming.sh
bash scripts/115_extra_datasets_summarize.sh
```

## 5. Post-hoc calibration and prompt-based checks

```bash
bash scripts/104_formal_posthoc_score_calibration.sh
bash scripts/108_formal_posthoc_summarize_all.sh
bash scripts/110_formal_posthoc_sanity_checks.sh
bash scripts/121_softprompt_representative_run.sh
bash scripts/125_peft_softprompt_run.sh
```

The GPTQ/Marlin soft-prompt scripts are intended as deployment-constrained stress tests rather than as a default training backend.

## 6. AWQ extension and SQuAD2 distribution diagnostics

```bash
bash scripts/128_awq_oldcore_full_run.sh
bash scripts/129_awq_oldcore_summarize.sh
bash scripts/133_extract_squad2_distribution_data.sh
bash scripts/134_plot_squad2_distribution_figures.sh
```

## 7. Disk hygiene

Quantized checkpoints and Hugging Face caches can be large. The scripts are designed to support deleting quantized checkpoints after prediction files and summaries are written. Keep private tokens, caches, model checkpoints, generated predictions, and raw outputs out of the repository.

## 8. Static and toy smoke tests

These checks do not download models. They verify importability/help text and the main DPQ calibration builder on a toy candidate/prediction pool.

```bash
bash scripts/smoke_static.sh
bash scripts/smoke_calib_builder_toy.sh
```
