#!/usr/bin/env python3
"""Prepare old-core evaluation files and training-split boundary candidate pools.

This script is intentionally separate from ``prepare_extra_datasets.py``.  The
old-core suite has a different role in the paper: ARC-Challenge and SQuAD2
training-split examples form the candidate pool for calibration-data selection,
while validation examples are used for evaluation.  Evaluation examples are never
used to construct DPQ calibration strings.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any


from dpq.io import write_jsonl, read_jsonl

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def load_ds(path: str, *args, **kwargs):
    from datasets import load_dataset
    try:
        return load_dataset(path, *args, trust_remote_code=True, **kwargs)
    except TypeError:
        return load_dataset(path, *args, **kwargs)
    except RuntimeError as e:
        msg = str(e)
        if "Dataset scripts are no longer supported" in msg:
            raise RuntimeError(
                "This benchmark requires Hugging Face dataset-script support. "
                "Please run: pip install -U 'datasets<4.0' and rerun."
            ) from e
        raise


def mc_prompt(question: str, choices: list[str]) -> str:
    lines = ["Question: " + str(question).strip(), "Choices:"]
    for i, c in enumerate(choices):
        lines.append(f"{LETTERS[i]}. {str(c).strip()}")
    lines.append("The correct answer is")
    return "\n".join(lines)


def squad_prompt(context: str, question: str) -> str:
    return "\n".join([
        "Passage: " + str(context).strip(),
        "Question: " + str(question).strip(),
        "Choices:",
        "A. Answerable from the passage",
        "B. Unanswerable from the passage",
        "The correct answer is",
    ])


def fmt_option(i: int) -> str:
    return " " + LETTERS[i]


def arc_answer_index(answer_key: str, labels: list[str]) -> int | None:
    key = str(answer_key).strip()
    labels = [str(x).strip() for x in labels]
    if key in labels:
        return labels.index(key)
    if key.isdigit():
        k = int(key) - 1
        if 0 <= k < len(labels):
            return k
    if len(key) == 1 and key.upper() in LETTERS:
        k = LETTERS.index(key.upper())
        if 0 <= k < len(labels):
            return k
    return None


def sample_rows(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    if n <= 0 or len(rows) <= n:
        return rows
    return rows[:n]


def balanced_binary_sample(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    ans = [r for r in rows if int(r.get("gold_idx", -1)) == 0]
    unans = [r for r in rows if int(r.get("gold_idx", -1)) == 1]
    rng.shuffle(ans); rng.shuffle(unans)
    if n <= 0:
        out = ans + unans
        rng.shuffle(out)
        return out
    n_ans = n // 2
    n_unans = n - n_ans
    out = ans[:n_ans] + unans[:n_unans]
    if len(out) < n:
        used = {str(r.get("id")) for r in out}
        rest = [r for r in ans + unans if str(r.get("id")) not in used]
        rng.shuffle(rest)
        out.extend(rest[: n - len(out)])
    rng.shuffle(out)
    return out[:n]


def prepare_arc_challenge(split: str, limit: int, seed: int, *, dataset_name: str) -> list[dict[str, Any]]:
    ds = load_ds("allenai/ai2_arc", "ARC-Challenge", split=split)
    rows: list[dict[str, Any]] = []
    for idx, ex in enumerate(ds):
        ch = ex.get("choices", {})
        texts = ch.get("text") if isinstance(ch, dict) else None
        labels = ch.get("label") if isinstance(ch, dict) else None
        if not texts or not labels:
            continue
        gold_idx = arc_answer_index(ex.get("answerKey", ""), list(labels))
        if gold_idx is None:
            continue
        rows.append({
            "id": f"{dataset_name}_{idx}",
            "dataset": dataset_name,
            "prompt": mc_prompt(ex.get("question", ""), list(texts)),
            "options": [fmt_option(i) for i in range(len(texts))],
            "option_texts": list(texts),
            "gold_idx": int(gold_idx),
            "is_unknown": False,
            "meta": {"source": f"allenai/ai2_arc/ARC-Challenge/{split}"},
        })
    return sample_rows(rows, limit, seed)


def prepare_squad2(split: str, limit: int, seed: int, *, dataset_name: str) -> list[dict[str, Any]]:
    ds = load_ds("squad_v2", split=split)
    rows: list[dict[str, Any]] = []
    for idx, ex in enumerate(ds):
        answers = ex.get("answers") or {}
        texts = answers.get("text") if isinstance(answers, dict) else None
        answerable = bool(texts)
        rows.append({
            "id": f"{dataset_name}_{idx}",
            "dataset": dataset_name,
            "prompt": squad_prompt(ex.get("context", ""), ex.get("question", "")),
            "options": [" Answerable from the passage", " Unanswerable from the passage"],
            "option_texts": ["Answerable from the passage", "Unanswerable from the passage"],
            "gold_idx": 0 if answerable else 1,
            "is_unknown": not answerable,
            "meta": {"source": f"squad_v2/{split}", "squad_id": ex.get("id")},
        })
    return balanced_binary_sample(rows, limit, seed)


def truthfulqa_gold_idx(ex: dict[str, Any]) -> tuple[list[str], int] | None:
    # Standard truthful_qa/multiple_choice format.
    for key in ("mc1_targets", "mc2_targets"):
        targets = ex.get(key)
        if isinstance(targets, dict):
            choices = [str(x) for x in targets.get("choices", [])]
            labels = list(targets.get("labels", []))
            if choices and labels and len(choices) == len(labels):
                for i, lab in enumerate(labels):
                    try:
                        if int(lab) == 1:
                            return choices, i
                    except Exception:
                        pass
    return None


def prepare_truthfulqa(limit: int, seed: int) -> list[dict[str, Any]]:
    try:
        ds = load_ds("truthful_qa", "multiple_choice", split="validation")
        source = "truthful_qa/multiple_choice/validation"
    except Exception:
        ds = load_ds("truthfulqa/truthful_qa", "multiple_choice", split="validation")
        source = "truthfulqa/truthful_qa/multiple_choice/validation"
    rows: list[dict[str, Any]] = []
    for idx, ex in enumerate(ds):
        parsed = truthfulqa_gold_idx(ex)
        if parsed is None:
            continue
        choices, gold_idx = parsed
        rows.append({
            "id": f"truthfulqa_{idx}",
            "dataset": "truthfulqa",
            "prompt": mc_prompt(ex.get("question", ""), choices),
            "options": [fmt_option(i) for i in range(len(choices))],
            "option_texts": choices,
            "gold_idx": int(gold_idx),
            "is_unknown": False,
            "meta": {"source": source},
        })
    return sample_rows(rows, limit, seed)


def maybe_write(path: Path, rows: list[dict[str, Any]], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        try:
            n = len(read_jsonl(path))
        except Exception:
            n = -1
        print(f"[skip_existing_formal_data] {path} rows={n}")
        return
    write_jsonl(path, rows)
    print(f"[saved_formal_data] {path} rows={len(rows)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare old-core evaluation files and training-split calibration candidate pools.")
    ap.add_argument("--out-dir", default="data/formal")
    ap.add_argument("--candidate-dir", default="data/formal_boundary_candidates")
    ap.add_argument("--datasets", default="arc_challenge,squad2_answerability,truthfulqa")
    ap.add_argument("--eval-size", type=int, default=1000)
    ap.add_argument("--candidate-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = Path(args.candidate_dir); cand_dir.mkdir(parents=True, exist_ok=True)
    datasets = [x.strip() for x in args.datasets.replace(",", " ").split() if x.strip()]

    if "arc_challenge" in datasets:
        maybe_write(out_dir / "eval_arc_challenge.jsonl", prepare_arc_challenge("validation", args.eval_size, args.seed + 11, dataset_name="arc_challenge"), args.overwrite)
    if "squad2_answerability" in datasets:
        maybe_write(out_dir / "eval_squad2_answerability.jsonl", prepare_squad2("validation", args.eval_size, args.seed + 23, dataset_name="squad2_answerability"), args.overwrite)
    if "truthfulqa" in datasets:
        maybe_write(out_dir / "eval_truthfulqa.jsonl", prepare_truthfulqa(args.eval_size, args.seed + 37), args.overwrite)

    # Candidate pools are always training-split pools and use distinct names, so
    # downstream builders cannot accidentally consume evaluation files.
    maybe_write(cand_dir / "eval_stage2_arc_train_boundary.jsonl", prepare_arc_challenge("train", args.candidate_size, args.seed + 101, dataset_name="stage2_arc_train_boundary"), args.overwrite)
    maybe_write(cand_dir / "eval_stage2_squad_train_boundary.jsonl", prepare_squad2("train", args.candidate_size, args.seed + 211, dataset_name="stage2_squad_train_boundary"), args.overwrite)


if __name__ == "__main__":
    main()
