# Data Schema

The public code expects JSONL files. The release does not include full datasets, model weights, prediction JSONL files, or quantized checkpoints.

## Evaluation JSONL

Default location examples:

```text
data/formal/eval_arc_challenge.jsonl
data/formal/eval_squad2_answerability.jsonl
data/formal/eval_truthfulqa.jsonl
data/formal_boundary_candidates/eval_stage2_arc_train_boundary.jsonl
data/formal_boundary_candidates/eval_stage2_squad_train_boundary.jsonl
data/formal/eval_arc_easy.jsonl
```

Each row should contain:

```json
{
  "id": "unique-example-id",
  "dataset": "squad2_answerability",
  "prompt": "Passage: ...\nQuestion: ...\nThe correct answer is",
  "options": [" Answerable from the passage", " Unanswerable from the passage"],
  "gold_idx": 0,
  "is_unknown": false,
  "meta": {}
}
```

For MCQA datasets, `options` contains the candidate answer strings and `gold_idx` is the integer index of the gold option.

## Calibration JSONL

Calibration files contain short text strings consumed by GPTQ/AWQ:

```json
{"id": "calib_0001", "text": "Question ... Answer ...", "kind": "boundary_high_doubt"}
```

Important locations used by the scripts:

```text
data/formal/calib_wikitext.jsonl
data/formal/calib_random_qa.jsonl
data/formal_ablation_calibs/<model_tag>/manifest.jsonl
data/formal_dataselect_calibs/<model_tag>/manifest.jsonl
data/formal_component_calibs/<model_tag>/manifest.jsonl
```

## Prediction JSONL

Evaluation scripts write:

```text
outputs/.../predictions/<model_tag>/<method>/<dataset>.jsonl
```

Each prediction row contains model scores/probabilities and derived fields:

```json
{
  "id": "unique-example-id",
  "model_tag": "qwen25_7b",
  "method": "gptq4_dpq_v2safe_s128_r75",
  "dataset": "squad2_answerability",
  "scores": [-0.4, -1.7],
  "probs": [0.785, 0.215],
  "pred_idx": 0,
  "gold_idx": 0,
  "correct": true,
  "confidence": 0.785,
  "entropy": 0.52,
  "is_unknown": false
}
```


## Split discipline

Old-core evaluation files in `data/formal/eval_*.jsonl` are used only for evaluation.
DPQ calibration builders consume training-split candidate pools from
`data/formal_boundary_candidates/` and full-precision candidate predictions from
`outputs/formal/boundary_candidate_preds/`. The `eval_` filename prefix under
`data/formal_boundary_candidates/` is only for compatibility with the shared
evaluation/scoring interface; those files are training-split candidate pools,
not held-out evaluation splits. Do not construct calibration files from
`data/formal/eval_*.jsonl`.
