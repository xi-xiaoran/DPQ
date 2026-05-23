#!/usr/bin/env python3
"""Build the main DPQ calibration recipes from training-split candidates.

The main paper recipes are model-specific because high-doubt/boundary examples
are selected from full-precision predictions on a training-split candidate pool.
This builder never reads evaluation JSONL files.  It consumes:

  data/formal_boundary_candidates/eval_stage2_arc_train_boundary.jsonl
  data/formal_boundary_candidates/eval_stage2_squad_train_boundary.jsonl
  outputs/formal/boundary_candidate_preds/<model_tag>/fp/*.jsonl

and writes per-model calibration manifests such as:

  data/formal_ablation_calibs/<model_tag>/calib_dpq_v2safe_s128_r75.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from itertools import cycle, islice
from pathlib import Path
from typing import Any, Iterable


from dpq.io import read_jsonl, write_jsonl
from dpq.metrics import entropy


def top2_margin(probs: Iterable[float]) -> float:
    vals = sorted([float(x) for x in probs], reverse=True)
    if len(vals) < 2:
        return 1.0
    return vals[0] - vals[1]


def calibration_text_with_gold(row: dict[str, Any]) -> str:
    prompt = str(row.get("prompt", "")).strip()
    options = list(row.get("options") or [])
    try:
        gold_idx = int(row.get("gold_idx", -1))
    except Exception:
        gold_idx = -1
    if 0 <= gold_idx < len(options):
        return prompt + str(options[gold_idx])
    return prompt


def calibration_text_with_fp_top(row: dict[str, Any], pred: dict[str, Any]) -> str:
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
            raise FileNotFoundError(f"Missing training-split candidate file: {path}")
        out[dataset] = read_jsonl(path)
    return out


def load_pred_map(pred_dir: Path, model_tag: str, dataset: str) -> dict[str, dict[str, Any]]:
    path = pred_dir / model_tag / "fp" / f"{dataset}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing FP candidate prediction file: {path}")
    rows = read_jsonl(path)
    return {str(r.get("id")): r for r in rows}


def scored_candidates(candidate_dir: Path, pred_dir: Path, model_tag: str, datasets: list[str]) -> list[dict[str, Any]]:
    rows_by_dataset = load_candidate_rows(candidate_dir, datasets)
    out: list[dict[str, Any]] = []
    for dataset, rows in rows_by_dataset.items():
        preds = load_pred_map(pred_dir, model_tag, dataset)
        for row in rows:
            rid = str(row.get("id"))
            pred = preds.get(rid)
            if pred is None:
                continue
            probs = [float(x) for x in (pred.get("probs") or [])]
            if len(probs) < 2:
                continue
            margin = top2_margin(probs)
            out.append({
                "dataset": dataset,
                "id": rid,
                "row": row,
                "pred": pred,
                "probs": probs,
                "margin": margin,
                "doubt": 1.0 - margin,
                "entropy": float(entropy(probs)),
                "gold_idx": int(row.get("gold_idx", pred.get("gold_idx", -1))),
                "is_unknown": bool(row.get("is_unknown", pred.get("is_unknown", False))),
            })
    if not out:
        raise RuntimeError("No scored candidates found. Check candidate-dir, pred-dir, model-tag, and ids.")
    return out


def split_key(item: dict[str, Any]) -> str:
    d = str(item["dataset"])
    if "arc" in d:
        return "arc"
    if "squad" in d:
        return "squad_unans" if int(item.get("gold_idx", -1)) == 1 else "squad_ans"
    return d


def select_balanced(items: list[dict[str, Any]], total: int, seed: int, *, score_key: str = "doubt", reverse: bool = True, random_select: bool = False) -> list[dict[str, Any]]:
    if total <= 0:
        return []
    rng = random.Random(seed)
    quotas = {
        "arc": total // 2,
        "squad_ans": (total - total // 2) // 2,
        "squad_unans": total - total // 2 - (total - total // 2) // 2,
    }
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for sp, k in quotas.items():
        group = [x for x in items if split_key(x) == sp]
        if random_select:
            rng.shuffle(group)
        else:
            group = sorted(group, key=lambda x: float(x.get(score_key, 0.0)), reverse=reverse)
        take = group[:k]
        selected.extend(take)
        used.update(f"{x['dataset']}::{x['id']}" for x in take)
    if len(selected) < total:
        rest = [x for x in items if f"{x['dataset']}::{x['id']}" not in used]
        if random_select:
            rng.shuffle(rest)
        else:
            rest = sorted(rest, key=lambda x: float(x.get(score_key, 0.0)), reverse=reverse)
        selected.extend(rest[: total - len(selected)])
    if len(selected) < total and selected:
        # Small smoke-test candidate pools may contain fewer rows than the paper
        # setting. Cycle selected examples rather than silently writing a short
        # calibration file. Real runs use sufficiently large training pools.
        selected = list(islice(cycle(selected), total))
    rng.shuffle(selected)
    return selected[:total]


def take_cycle(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    if n <= 0:
        return []
    if not rows:
        raise RuntimeError("No anchor rows available")
    rng = random.Random(seed)
    base = list(rows)
    rng.shuffle(base)
    if len(base) >= n:
        return base[:n]
    return list(islice(cycle(base), n))


def make_anchor_rows(anchor_rows: list[dict[str, Any]], n: int, seed: int, prefix: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, r in enumerate(take_cycle(anchor_rows, n, seed)):
        out.append({
            "id": f"{prefix}_{i}_{r.get('id', i)}",
            "text": str(r.get("text") or r.get("prompt") or "").strip(),
            "kind": str(r.get("kind", "generic_anchor")),
            "source_id": str(r.get("id", i)),
        })
    return [r for r in out if r["text"]]


def candidate_to_calib_rows(selected: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, item in enumerate(selected):
        row = item["row"]
        pred = item["pred"]
        rows.append({
            "id": f"{method}_{i}_{item['id']}",
            "text": calibration_text_with_fp_top(row, pred),
            "kind": "boundary_high_doubt",
            "source_dataset": item["dataset"],
            "source_id": item["id"],
            "fp_margin": float(item.get("margin", 0.0)),
            "fp_doubt": float(item.get("doubt", 0.0)),
            "fp_entropy": float(item.get("entropy", 0.0)),
            "is_unknown": bool(item.get("is_unknown", False)),
        })
    return rows


def build_random_qa_from_candidates(candidate_dir: Path, datasets: list[str], size: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows_by_dataset = load_candidate_rows(candidate_dir, datasets)
    items: list[dict[str, Any]] = []
    for dataset, rows in rows_by_dataset.items():
        for row in rows:
            text = calibration_text_with_gold(row)
            if text:
                items.append({"dataset": dataset, "id": str(row.get("id")), "text": text})
    rng.shuffle(items)
    if not items:
        raise RuntimeError("No training-split candidate rows available for random QA anchors")
    selected = list(islice(cycle(items), size)) if len(items) < size else items[:size]
    return [{"id": f"randomqa_{i}_{r['id']}", "text": r["text"], "kind": "random_qa_anchor", "source_dataset": r["dataset"], "source_id": r["id"]} for i, r in enumerate(selected)]


def build_wikitext(size: int, seed: int, min_chars: int, max_chars: int) -> list[dict[str, Any]]:
    from datasets import load_dataset
    attempts = [
        ("wikitext", "wikitext-2-raw-v1"),
        ("Salesforce/wikitext", "wikitext-2-raw-v1"),
    ]
    last_error: Exception | None = None
    ds = None
    source = ""
    for name, config in attempts:
        try:
            ds = load_dataset(name, config, split="train")
            source = f"{name}/{config}/train"
            break
        except Exception as exc:
            last_error = exc
    if ds is None:
        raise RuntimeError(f"Could not load WikiText train split for generic anchors. Last error: {last_error}")
    rows: list[dict[str, Any]] = []
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    for idx in idxs:
        text = str(ds[int(idx)].get("text", "")).strip()
        text = " ".join(text.split())
        if len(text) < min_chars:
            continue
        if len(text) > max_chars:
            text = text[:max_chars]
        rows.append({"id": f"wikitext_{len(rows)}", "text": text, "kind": "wikitext_anchor", "meta": {"source": source}})
        if len(rows) >= size:
            break
    if len(rows) < size:
        raise RuntimeError(f"Only collected {len(rows)} WikiText rows; expected {size}")
    return rows


def write_rows(path: Path, rows: list[dict[str, Any]], method: str, model_tag: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, rows)
    counts: dict[str, int] = {}
    for r in rows:
        k = str(r.get("kind", "unknown"))
        counts[k] = counts.get(k, 0) + 1
    print(json.dumps({"event": "saved_dpq_calibration", "path": str(path), "method": method, "model_tag": model_tag, "n": len(rows), "kind_counts": counts}, ensure_ascii=False, indent=2))


def build_mixed_recipe(items: list[dict[str, Any]], anchors: list[dict[str, Any]], size: int, ratio: float, seed: int, name: str) -> list[dict[str, Any]]:
    n_boundary = int(size * ratio)
    boundary = candidate_to_calib_rows(select_balanced(items, n_boundary, seed, score_key="doubt", reverse=True), name)
    anchor = make_anchor_rows(anchors, size - n_boundary, seed + 17, f"{name}_anchor")
    rows = boundary + anchor
    random.Random(seed + 31).shuffle(rows)
    return rows[:size]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build main DPQ calibration recipes without using evaluation examples.")
    ap.add_argument("--mode", choices=["global", "model", "all"], default="all")
    ap.add_argument("--candidate-dir", default="data/formal_boundary_candidates")
    ap.add_argument("--pred-dir", default="outputs/formal/boundary_candidate_preds")
    ap.add_argument("--out-dir", default="data/formal_ablation_calibs")
    ap.add_argument("--anchor-dir", default="data/formal")
    ap.add_argument("--model-tag", default="")
    ap.add_argument("--datasets", default="stage2_arc_train_boundary,stage2_squad_train_boundary")
    ap.add_argument("--anchor-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--wikitext-min-chars", type=int, default=64)
    ap.add_argument("--wikitext-max-chars", type=int, default=2048)
    args = ap.parse_args()

    candidate_dir = Path(args.candidate_dir)
    pred_dir = Path(args.pred_dir)
    out_root = Path(args.out_dir)
    anchor_dir = Path(args.anchor_dir)
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    anchor_size = int(args.anchor_size)

    if args.mode in {"global", "all"}:
        anchor_dir.mkdir(parents=True, exist_ok=True)
        wiki_path = anchor_dir / "calib_wikitext.jsonl"
        rand_path = anchor_dir / "calib_random_qa.jsonl"
        if wiki_path.exists():
            print(f"[skip_existing] {wiki_path}")
        else:
            write_rows(wiki_path, build_wikitext(anchor_size, args.seed + 1, args.wikitext_min_chars, args.wikitext_max_chars), "wikitext")
        if rand_path.exists():
            print(f"[skip_existing] {rand_path}")
        else:
            write_rows(rand_path, build_random_qa_from_candidates(candidate_dir, datasets, anchor_size, args.seed + 2), "random_qa")

    if args.mode in {"model", "all"}:
        if not args.model_tag:
            raise SystemExit("--model-tag is required for --mode model/all")
        wiki_path = anchor_dir / "calib_wikitext.jsonl"
        rand_path = anchor_dir / "calib_random_qa.jsonl"
        if not wiki_path.exists() or not rand_path.exists():
            raise FileNotFoundError("Missing global anchors; run --mode global first")
        anchors = read_jsonl(wiki_path) + read_jsonl(rand_path)
        items = scored_candidates(candidate_dir, pred_dir, args.model_tag, datasets)
        model_dir = out_root / args.model_tag
        model_dir.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = [
            {"name": "wikitext", "calib_file": str(wiki_path), "calib_size": 128, "family": "generic_text"},
            {"name": "random_qa", "calib_file": str(rand_path), "calib_size": 128, "family": "task_random_anchor"},
        ]

        recipes: list[tuple[str, int, float, str]] = [
            ("dpq_v2safe_s64_r50", 64, 0.50, "mixed"),
            ("dpq_v2safe_s128_r0", 128, 0.00, "mixed"),
            ("dpq_v2safe_s128_r25", 128, 0.25, "mixed"),
            ("dpq_v2safe_s128_r50", 128, 0.50, "mixed"),
            ("dpq_v2safe_s128_r75", 128, 0.75, "mixed"),
            ("dpq_v2safe_s128_r100", 128, 1.00, "mixed"),
            ("dpq_v2safe_s256_r50", 256, 0.50, "mixed"),
        ]
        for j, (name, size, ratio, family) in enumerate(recipes):
            path = model_dir / f"calib_{name}.jsonl"
            if path.exists():
                print(f"[skip_existing] {path}")
            else:
                write_rows(path, build_mixed_recipe(items, anchors, size, ratio, args.seed + 100 * j, name), name, args.model_tag)
            entries.append({"name": name, "calib_file": str(path), "calib_size": size, "family": family, "boundary_ratio": ratio})

        bo_name = "dpq_v2safe_boundary_only_s128"
        bo_path = model_dir / f"calib_{bo_name}.jsonl"
        if bo_path.exists():
            print(f"[skip_existing] {bo_path}")
        else:
            selected = select_balanced(items, 128, args.seed + 801, score_key="doubt", reverse=True)
            write_rows(bo_path, candidate_to_calib_rows(selected, bo_name), bo_name, args.model_tag)
        entries.append({"name": bo_name, "calib_file": str(bo_path), "calib_size": 128, "family": "boundary_only", "boundary_ratio": 1.0})

        br_name = "dpq_v2safe_boundary_random_s128"
        br_path = model_dir / f"calib_{br_name}.jsonl"
        if br_path.exists():
            print(f"[skip_existing] {br_path}")
        else:
            selected = select_balanced(items, 128, args.seed + 811, random_select=True)
            write_rows(br_path, candidate_to_calib_rows(selected, br_name), br_name, args.model_tag)
        entries.append({"name": br_name, "calib_file": str(br_path), "calib_size": 128, "family": "boundary_random", "boundary_ratio": 1.0})

        write_jsonl(model_dir / "manifest.jsonl", entries)
        print(f"[saved_manifest] {model_dir / 'manifest.jsonl'} ({len(entries)} methods)")


if __name__ == "__main__":
    main()
