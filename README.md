# Doubt-Preserving Quantization (DPQ)

This repository contains the code for the paper **Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models**.

DPQ is a pre-quantization calibration-data selection strategy. It changes the calibration strings used by GPTQ/AWQ-style post-training quantization, but does not modify the quantizer kernel or add inference-time overhead.

## Representative result

The figure below illustrates the SQuAD2 answerability preservation result from the paper. It reports the ECDF area to the full-precision answerability distribution; lower values indicate closer preservation of full-precision behavior.

![SQuAD2 answerability ECDF area to full precision](assets/squad2_ecdf_area_to_fp_bars.png)

## Artifact note

This repository does not redistribute model weights, datasets, Hugging Face caches, quantized checkpoints, prediction JSONL files, raw outputs, or private credentials. Please obtain public model checkpoints and benchmark datasets from their official sources and follow their corresponding licenses or terms of use.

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
