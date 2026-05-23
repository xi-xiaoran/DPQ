#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset


def load_ds(path: str, *args, **kwargs):
    """Load a HF dataset robustly across datasets 3.x/4.x.

    Some classic benchmarks such as PIQA are still script-based on the Hub.
    With datasets>=4.0, Hub dataset scripts are no longer supported. In that
    case we raise a clear error asking the user to use datasets<4.0.
    """
    try:
        return load_dataset(path, *args, trust_remote_code=True, **kwargs)
    except TypeError:
        # Older datasets versions may not expose trust_remote_code.
        return load_dataset(path, *args, **kwargs)
    except RuntimeError as e:
        msg = str(e)
        if "Dataset scripts are no longer supported" in msg:
            raise RuntimeError(
                "This benchmark requires Hugging Face dataset-script support. "
                "Your installed `datasets` version appears to be >=4.0 where "
                "Hub dataset scripts are disabled. Please run: "
                "pip install -U \"datasets<4.0\" "
                "and then rerun scripts/112_extra_prepare_datasets.sh."
            ) from e
        raise

from dpq.io import write_jsonl, read_jsonl

LETTERS = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')


def mc_prompt(question: str, choices: list[str]) -> str:
    lines = ["Question: " + str(question).strip(), "Choices:"]
    for i, c in enumerate(choices):
        lines.append(f"{LETTERS[i]}. {str(c).strip()}")
    lines.append("The correct answer is")
    return "\n".join(lines)


def yn_prompt(question: str, passage: str | None = None) -> str:
    lines = []
    if passage:
        lines.append("Passage: " + str(passage).strip())
    lines.append("Question: " + str(question).strip())
    lines.append("Choices:")
    lines.append("A. Yes")
    lines.append("B. No")
    lines.append("The correct answer is")
    return "\n".join(lines)


def fmt_option(i: int) -> str:
    return " " + LETTERS[i]


def sample_rows(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    if n <= 0 or len(rows) <= n:
        return rows
    return rows[:n]


def arc_answer_index(answer_key: str, labels: list[str]) -> int | None:
    key = str(answer_key).strip()
    labels = [str(x).strip() for x in labels]
    if key in labels:
        return labels.index(key)
    if key.isdigit():
        k = int(key) - 1
        if 0 <= k < len(labels):
            return k
    return None


def prepare_arc_easy(eval_size: int, seed: int) -> list[dict[str, Any]]:
    ds = load_ds('allenai/ai2_arc', 'ARC-Easy', split='validation')
    rows = []
    for idx, ex in enumerate(ds):
        ch = ex.get('choices', {})
        texts = ch.get('text') if isinstance(ch, dict) else None
        labels = ch.get('label') if isinstance(ch, dict) else None
        if not texts or not labels:
            continue
        gold_idx = arc_answer_index(ex.get('answerKey', ''), list(labels))
        if gold_idx is None:
            continue
        rows.append({
            'id': f'arc_easy_{idx}',
            'dataset': 'arc_easy',
            'prompt': mc_prompt(ex.get('question', ''), list(texts)),
            'options': [fmt_option(i) for i in range(len(texts))],
            'option_texts': list(texts),
            'gold_idx': gold_idx,
            'is_unknown': False,
            'meta': {'source': 'allenai/ai2_arc/ARC-Easy/validation'},
        })
    return sample_rows(rows, eval_size, seed)


def prepare_boolq(eval_size: int, seed: int) -> list[dict[str, Any]]:
    try:
        ds = load_ds('boolq', split='validation')
        source = 'boolq/validation'
    except Exception:
        ds = load_ds('google/boolq', split='validation')
        source = 'google/boolq/validation'
    rows = []
    for idx, ex in enumerate(ds):
        ans = bool(ex.get('answer'))
        rows.append({
            'id': f'boolq_{idx}',
            'dataset': 'boolq',
            'prompt': yn_prompt(ex.get('question', ''), ex.get('passage', '')),
            'options': [' Yes', ' No'],
            'option_texts': ['Yes', 'No'],
            'gold_idx': 0 if ans else 1,
            'is_unknown': False,
            'meta': {'source': source},
        })
    return sample_rows(rows, eval_size, seed)


def prepare_piqa(eval_size: int, seed: int) -> list[dict[str, Any]]:
    try:
        ds = load_ds('ybisk/piqa', split='validation')
        source = 'ybisk/piqa/validation'
    except Exception:
        ds = load_ds('piqa', split='validation')
        source = 'piqa/validation'
    rows = []
    for idx, ex in enumerate(ds):
        if ex.get('label') is None:
            continue
        choices = [str(ex.get('sol1', '')).strip(), str(ex.get('sol2', '')).strip()]
        if not all(choices):
            continue
        rows.append({
            'id': f'piqa_{idx}',
            'dataset': 'piqa',
            'prompt': mc_prompt(str(ex.get('goal', '')), choices),
            'options': [' A', ' B'],
            'option_texts': choices,
            'gold_idx': int(ex.get('label')),
            'is_unknown': False,
            'meta': {'source': source},
        })
    return sample_rows(rows, eval_size, seed)


def prepare_hellaswag(eval_size: int, seed: int) -> list[dict[str, Any]]:
    ds = load_ds('hellaswag', split='validation')
    rows = []
    for idx, ex in enumerate(ds):
        endings = [str(x).strip() for x in ex.get('endings', [])]
        if not endings:
            continue
        try:
            gold_idx = int(ex.get('label'))
        except Exception:
            continue
        ctx = str(ex.get('ctx') or (str(ex.get('ctx_a', '')) + ' ' + str(ex.get('ctx_b', '')))).strip()
        q = "Choose the most plausible continuation.\nContext: " + ctx
        rows.append({
            'id': f'hellaswag_{idx}',
            'dataset': 'hellaswag',
            'prompt': mc_prompt(q, endings),
            'options': [fmt_option(i) for i in range(len(endings))],
            'option_texts': endings,
            'gold_idx': gold_idx,
            'is_unknown': False,
            'meta': {'source': 'hellaswag/validation'},
        })
    return sample_rows(rows, eval_size, seed)


def prepare_openbookqa(eval_size: int, seed: int) -> list[dict[str, Any]]:
    try:
        ds = load_ds('allenai/openbookqa', 'main', split='validation')
        source = 'allenai/openbookqa/main/validation'
    except Exception:
        ds = load_ds('openbookqa', 'main', split='validation')
        source = 'openbookqa/main/validation'
    rows = []
    for idx, ex in enumerate(ds):
        ch = ex.get('choices', {})
        texts = ch.get('text') if isinstance(ch, dict) else None
        labels = ch.get('label') if isinstance(ch, dict) else None
        if not texts or not labels:
            continue
        gold_idx = arc_answer_index(ex.get('answerKey', ''), list(labels))
        if gold_idx is None:
            continue
        question = ex.get('question_stem') or ex.get('question') or ''
        rows.append({
            'id': f'openbookqa_{idx}',
            'dataset': 'openbookqa',
            'prompt': mc_prompt(question, list(texts)),
            'options': [fmt_option(i) for i in range(len(texts))],
            'option_texts': list(texts),
            'gold_idx': gold_idx,
            'is_unknown': False,
            'meta': {'source': source},
        })
    return sample_rows(rows, eval_size, seed)


def prepare_commonsenseqa(eval_size: int, seed: int) -> list[dict[str, Any]]:
    try:
        ds = load_ds('commonsense_qa', split='validation')
        source = 'commonsense_qa/validation'
    except Exception:
        ds = load_ds('tau/commonsense_qa', split='validation')
        source = 'tau/commonsense_qa/validation'
    rows = []
    for idx, ex in enumerate(ds):
        ch = ex.get('choices', {})
        texts = ch.get('text') if isinstance(ch, dict) else None
        labels = ch.get('label') if isinstance(ch, dict) else None
        if not texts or not labels:
            continue
        gold_idx = arc_answer_index(ex.get('answerKey', ''), list(labels))
        if gold_idx is None:
            continue
        rows.append({
            'id': f'commonsenseqa_{idx}',
            'dataset': 'commonsenseqa',
            'prompt': mc_prompt(ex.get('question', ''), list(texts)),
            'options': [fmt_option(i) for i in range(len(texts))],
            'option_texts': list(texts),
            'gold_idx': gold_idx,
            'is_unknown': False,
            'meta': {'source': source},
        })
    return sample_rows(rows, eval_size, seed)


BUILDERS = {
    'arc_easy': prepare_arc_easy,
    'boolq': prepare_boolq,
    'piqa': prepare_piqa,
    'hellaswag': prepare_hellaswag,
    'openbookqa': prepare_openbookqa,
    'commonsenseqa': prepare_commonsenseqa,
}


def main() -> None:
    ap = argparse.ArgumentParser(description='Prepare extra formal evaluation datasets for DPQ.')
    ap.add_argument('--out-dir', default='data/formal')
    ap.add_argument('--datasets', default='arc_easy,boolq,piqa,hellaswag,openbookqa,commonsenseqa')
    ap.add_argument('--eval-size', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = [x.strip() for x in args.datasets.replace(',', ' ').split() if x.strip()]
    for i, name in enumerate(datasets):
        if name not in BUILDERS:
            raise ValueError(f'Unknown extra dataset: {name}. Available: {sorted(BUILDERS)}')
        out_path = out_dir / f'eval_{name}.jsonl'
        if out_path.exists() and not args.overwrite:
            try:
                n = len(read_jsonl(out_path))
            except Exception:
                n = -1
            print(f'[skip_existing_extra_dataset] {out_path} rows={n}')
            continue
        rows = BUILDERS[name](args.eval_size, args.seed + 1009 * i)
        write_jsonl(out_path, rows)
        print(f'[saved_extra_dataset] {out_path} rows={len(rows)}')


if __name__ == '__main__':
    main()
