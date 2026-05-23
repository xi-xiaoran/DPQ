#!/usr/bin/env python3
"""Build DPQ component-ablation calibration sets.

This script adds only the missing *pre-quantization* mechanism ablations for
DPQ. It deliberately reuses the existing margin/uncertainty-only baseline from
``outputs/formal_ext_dataselect`` instead of rebuilding/requantizing it:
``gptq4_uncertainty_only_s128`` was constructed by low top-1/top-2 margin with
entropy tie-break and is therefore the reusable margin-only ablation.

New calibration names produced here:
  - dpq_confidence_only_s128
  - dpq_entropy_only_s128
  - dpq_answerability_only_s128
  - low_doubt_qa_s128
  - high_nll_qa_s128

After GPTQ, method names become ``gptq4_<name>``.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from dpq.io import read_jsonl, write_jsonl
from dpq.metrics import entropy as entropy_fn


def top2_margin(probs: Iterable[float]) -> float:
    vals = sorted([float(x) for x in probs], reverse=True)
    if len(vals) < 2:
        return 1.0
    return vals[0] - vals[1]


def max_confidence(probs: Iterable[float]) -> float:
    vals = [float(x) for x in probs]
    return max(vals) if vals else 0.0


def safe_gold_prob(probs: list[float], gold_idx: int, eps: float = 1e-12) -> float:
    if 0 <= gold_idx < len(probs):
        return max(float(probs[gold_idx]), eps)
    return eps


def calibration_text_with_gold(row: dict[str, Any]) -> str:
    prompt = str(row.get("prompt", "")).strip()
    options = list(row.get("options") or [])
    gold_idx = int(row.get("gold_idx", -1))
    if 0 <= gold_idx < len(options):
        return prompt + str(options[gold_idx])
    return prompt


def calibration_text_with_fp_top(row: dict[str, Any], pred: dict[str, Any]) -> str:
    """Boundary-string policy used by DPQ component variants.

    Selection scores may differ (confidence-only, entropy-only, answerability-only,
    high-NLL controls), but the calibration text follows the paper convention: the
    selected prompt is concatenated with the full-precision top option. If an old
    prediction row lacks pred_idx, fall back to the gold option rather than writing
    an empty string.
    """
    prompt = str(row.get("prompt", "")).strip()
    options = list(row.get("options") or [])
    try:
        pred_idx = int(pred.get("pred_idx", -1))
    except Exception:
        pred_idx = -1
    if 0 <= pred_idx < len(options):
        return prompt + str(options[pred_idx])
    return calibration_text_with_gold(row)


def load_candidate_rows(candidate_dir: Path, datasets: list[str]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for dataset in datasets:
        path = candidate_dir / f"eval_{dataset}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing candidate file: {path}")
        out[dataset] = read_jsonl(path)
    return out


def load_pred_map(pred_dir: Path, model_tag: str, dataset: str) -> dict[str, dict[str, Any]]:
    path = pred_dir / model_tag / "fp" / f"{dataset}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing FP candidate prediction file: {path}")
    rows = read_jsonl(path)
    return {str(r.get("id")): r for r in rows}


def scored_candidates(
    *,
    candidate_dir: Path,
    pred_dir: Path,
    model_tag: str,
    datasets: list[str],
) -> list[dict[str, Any]]:
    candidates_by_dataset = load_candidate_rows(candidate_dir, datasets)
    out: list[dict[str, Any]] = []
    for dataset, rows in candidates_by_dataset.items():
        preds = load_pred_map(pred_dir, model_tag, dataset)
        for row in rows:
            rid = str(row.get("id"))
            pred = preds.get(rid)
            if pred is None:
                continue
            probs = [float(x) for x in (pred.get("probs") or [])]
            if len(probs) < 2:
                continue
            gold_idx = int(row.get("gold_idx", pred.get("gold_idx", -1)))
            margin = top2_margin(probs)
            conf = max_confidence(probs)
            ent = float(entropy_fn(probs))
            gold_prob = safe_gold_prob(probs, gold_idx)
            scores = pred.get("scores") or []
            if 0 <= gold_idx < len(scores):
                # Larger model score usually means lower NLL. Use negative score
                # as a secondary hard-example signal; gold_prob_nll is primary
                # because it is normalized across option counts.
                neg_gold_score = -float(scores[gold_idx])
            else:
                neg_gold_score = float("nan")
            out.append({
                "dataset": dataset,
                "id": rid,
                "row": row,
                "pred": pred,
                "probs": probs,
                "gold_idx": gold_idx,
                "pred_idx": int(pred.get("pred_idx", -1)),
                "correct": bool(pred.get("correct", False)),
                "margin": margin,
                "confidence": conf,
                "entropy": ent,
                "gold_prob": gold_prob,
                "gold_nll": -math.log(gold_prob),
                "neg_gold_score": neg_gold_score,
                "is_unknown": bool(row.get("is_unknown", pred.get("is_unknown", False))),
            })
    if not out:
        raise RuntimeError("No scored candidates found. Check candidate-dir/pred-dir/model-tag.")
    return out


def split_key(item: dict[str, Any]) -> str:
    d = str(item["dataset"])
    if "arc" in d:
        return "arc"
    if "squad" in d:
        return "squad_unans" if int(item.get("gold_idx", -1)) == 1 else "squad_ans"
    return d


def balanced_take(
    items: list[dict[str, Any]],
    total: int,
    seed: int,
    *,
    sort_key,
    reverse: bool,
    include_splits: list[str] | None = None,
    quotas: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Take a balanced calibration subset after sorting each split.

    Default quotas match prior DPQ/data-select builders: 1/2 ARC, 1/4 SQuAD2
    answerable, 1/4 SQuAD2 unanswerable. For answerability-only we can pass
    quotas={squad_ans: total/2, squad_unans: total/2} and omit ARC.
    """
    rng = random.Random(seed)
    if quotas is None:
        n_arc = total // 2
        n_squad = total - n_arc
        quotas = {
            "arc": n_arc,
            "squad_ans": n_squad // 2,
            "squad_unans": n_squad - n_squad // 2,
        }
    if include_splits is None:
        include_splits = list(quotas.keys())

    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for sp in include_splits:
        kk = int(quotas.get(sp, 0))
        if kk <= 0:
            continue
        group = [x for x in items if split_key(x) == sp]
        group = sorted(group, key=sort_key, reverse=reverse)
        take = group[:kk]
        selected.extend(take)
        used_ids.update(str(x["id"]) for x in take)

    if len(selected) < total:
        # Backfill from allowed splits first; if still short, from all candidates.
        allowed = [x for x in items if split_key(x) in include_splits and str(x["id"]) not in used_ids]
        allowed = sorted(allowed, key=sort_key, reverse=reverse)
        for x in allowed:
            if len(selected) >= total:
                break
            selected.append(x)
            used_ids.add(str(x["id"]))
    if len(selected) < total:
        rest = [x for x in items if str(x["id"]) not in used_ids]
        rest = sorted(rest, key=sort_key, reverse=reverse)
        selected.extend(rest[: total - len(selected)])
    rng.shuffle(selected)
    return selected[:total]


def write_rows(path: Path, rows: list[dict[str, Any]], method: str, model_tag: str) -> None:
    write_jsonl(path, rows)
    counts: dict[str, int] = {}
    for r in rows:
        k = str(r.get("kind", "unknown"))
        counts[k] = counts.get(k, 0) + 1
    print(json.dumps({
        "event": "saved_component_calibration",
        "path": str(path),
        "method": method,
        "model_tag": model_tag,
        "n": len(rows),
        "kind_counts": counts,
    }, ensure_ascii=False, indent=2))


def to_calib_rows(selected: list[dict[str, Any]], name: str, score_fields: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, item in enumerate(selected):
        row = {
            "id": f"{name}_{i}_{item['id']}",
            "text": calibration_text_with_fp_top(item["row"], item["pred"]),
            "calibration_text_policy": "fp_top_option",
            "kind": f"{name}_{item['dataset']}",
            "source_id": item["id"],
            "source_dataset": item["dataset"],
            "gold_idx": int(item.get("gold_idx", -1)),
            "pred_idx": int(item.get("pred_idx", -1)),
            "is_unknown": bool(item.get("is_unknown", False)),
        }
        for f in score_fields:
            v = item.get(f)
            if isinstance(v, (float, int)) and math.isfinite(float(v)):
                row[f] = f"{float(v):.8f}"
            else:
                row[f] = ""
        out.append(row)
    return out


def build_methods(items: list[dict[str, Any]], size: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    # Reusable component definitions.  Existing gptq4_uncertainty_only_s128 is
    # the margin-only ablation, so we intentionally do not rebuild margin_only.
    methods: dict[str, list[dict[str, Any]]] = {}

    # Low confidence = high doubt from max probability alone.
    sel = balanced_take(items, size, seed + 11, sort_key=lambda x: (x["confidence"], x["id"]), reverse=False)
    methods[f"dpq_confidence_only_s{size}"] = to_calib_rows(sel, "dpq_confidence_only", ["confidence", "margin", "entropy", "gold_nll"])

    # High entropy = high doubt from distributional spread alone.
    sel = balanced_take(items, size, seed + 13, sort_key=lambda x: (x["entropy"], -x["confidence"], x["id"]), reverse=True)
    methods[f"dpq_entropy_only_s{size}"] = to_calib_rows(sel, "dpq_entropy_only", ["entropy", "confidence", "margin", "gold_nll"])

    # Answerability-only: only SQuAD2 answerability candidates, balanced between
    # answerable/unanswerable, ranked by two-class ambiguity plus gold risk.
    squad_items = [x for x in items if "squad" in str(x["dataset"])]
    quotas = {"squad_ans": size // 2, "squad_unans": size - size // 2}
    def answerability_score(x: dict[str, Any]) -> tuple[float, float, str]:
        probs = x.get("probs") or []
        # For SQuAD2, option 0 = answerable, option 1 = unanswerable.
        if len(probs) >= 2:
            p_a = float(probs[0])
            p_u = float(probs[1])
            ambiguity = -abs(p_a - p_u)  # larger is closer to boundary
            wrong_prob = p_u if int(x.get("gold_idx", -1)) == 0 else p_a
        else:
            ambiguity = -1.0
            wrong_prob = 0.0
        return (ambiguity, wrong_prob, str(x["id"]))
    sel = balanced_take(
        squad_items,
        size,
        seed + 17,
        sort_key=answerability_score,
        reverse=True,
        include_splits=["squad_ans", "squad_unans"],
        quotas=quotas,
    )
    methods[f"dpq_answerability_only_s{size}"] = to_calib_rows(sel, "dpq_answerability_only", ["confidence", "margin", "entropy", "gold_nll"])

    # Easy/low-doubt negative control: high confidence, large margin, low entropy.
    sel = balanced_take(
        items,
        size,
        seed + 19,
        sort_key=lambda x: (x["confidence"], x["margin"], -x["entropy"], x["id"]),
        reverse=True,
    )
    methods[f"low_doubt_qa_s{size}"] = to_calib_rows(sel, "low_doubt_qa", ["confidence", "margin", "entropy", "gold_nll"])

    # Hard-example baseline: high NLL of the gold option.  This is intentionally
    # not the same as high doubt; wrong-but-confident examples can rank high here.
    sel = balanced_take(
        items,
        size,
        seed + 23,
        sort_key=lambda x: (x["gold_nll"], x["neg_gold_score"] if math.isfinite(float(x.get("neg_gold_score", float("nan")))) else 0.0, x["id"]),
        reverse=True,
    )
    methods[f"high_nll_qa_s{size}"] = to_calib_rows(sel, "high_nll_qa", ["gold_nll", "confidence", "margin", "entropy"])

    return methods


def write_manifest(model_dir: Path, entries: list[dict[str, Any]]) -> None:
    write_jsonl(model_dir / "manifest.jsonl", entries)
    print(f"[saved_manifest] {model_dir / 'manifest.jsonl'} ({len(entries)} methods)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-dir", default="data/formal_boundary_candidates")
    ap.add_argument("--pred-dir", default="outputs/formal/boundary_candidate_preds")
    ap.add_argument("--out-dir", default="data/formal_component_calibs")
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--datasets", default="stage2_arc_train_boundary,stage2_squad_train_boundary")
    ap.add_argument("--calib-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=5252)
    args = ap.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    out_root = Path(args.out_dir)
    model_dir = out_root / args.model_tag
    model_dir.mkdir(parents=True, exist_ok=True)

    items = scored_candidates(
        candidate_dir=Path(args.candidate_dir),
        pred_dir=Path(args.pred_dir),
        model_tag=args.model_tag,
        datasets=datasets,
    )
    methods = build_methods(items, int(args.calib_size), int(args.seed))

    entries: list[dict[str, Any]] = []
    for name, rows in methods.items():
        path = model_dir / f"calib_{name}.jsonl"
        if path.exists():
            print(f"[skip_existing] {path}")
        else:
            write_rows(path, rows, name, args.model_tag)
        family = "dpq_score_component" if name.startswith("dpq_") else "negative_control"
        entries.append({"name": name, "calib_file": str(path), "calib_size": int(args.calib_size), "family": family})

    write_manifest(model_dir, entries)


if __name__ == "__main__":
    main()
