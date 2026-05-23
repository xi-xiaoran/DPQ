#!/usr/bin/env python3
"""Build data-selection baseline calibration data-selection baselines for DPQ.

This module intentionally builds *pre-quantization* calibration sets only.  It
adds generic data-selection baselines that are not designed specifically for
uncertainty preservation, so the paper can distinguish DPQ's boundary-aware
construction from stronger calibration-data alternatives.

New method names produced by this script:
  - c4_s128
  - task_balanced_random_s128
  - uncertainty_only_s128
  - activation_kcenter_s128
  - selfcalib_s128

The resulting GPTQ methods become gptq4_<name> through quantize_gptq.py.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from datasets import load_dataset

from dpq.io import read_jsonl, write_jsonl
from dpq.metrics import entropy
from dpq.modeling import load_model_and_tokenizer

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def option_label(i: int) -> str:
    return " " + LETTERS[i]


def top2_margin(probs: Iterable[float]) -> float:
    vals = sorted([float(x) for x in probs], reverse=True)
    if len(vals) < 2:
        return 1.0
    return vals[0] - vals[1]


def pad_probs(probs: list[float], width: int = 8) -> list[float]:
    vals = [float(x) for x in probs[:width]]
    vals.extend([0.0] * max(0, width - len(vals)))
    return vals


def calibration_text_with_gold(row: dict[str, Any]) -> str:
    prompt = str(row.get("prompt", "")).strip()
    options = list(row.get("options") or [])
    gold_idx = int(row.get("gold_idx", -1))
    if 0 <= gold_idx < len(options):
        return prompt + str(options[gold_idx])
    # Safe fallback for malformed rows.  This should be rare; keeping the prompt
    # is better than crashing after a long candidate-scoring job.
    return prompt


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
            margin = top2_margin(probs)
            out.append({
                "dataset": dataset,
                "id": rid,
                "row": row,
                "pred": pred,
                "probs": probs,
                "margin": margin,
                "entropy": entropy(probs),
                "is_unknown": bool(row.get("is_unknown", False)),
                "gold_idx": int(row.get("gold_idx", -1)),
            })
    if not out:
        raise RuntimeError("No scored candidates found. Check candidate-dir/pred-dir/model-tag.")
    return out


def summarize_and_write(path: Path, rows: list[dict[str, Any]], extra_meta: dict[str, Any] | None = None) -> None:
    write_jsonl(path, rows)
    kind_counts: dict[str, int] = {}
    for r in rows:
        k = str(r.get("kind", "unknown"))
        kind_counts[k] = kind_counts.get(k, 0) + 1
    meta = {"path": str(path), "n": len(rows), "kind_counts": kind_counts}
    if extra_meta:
        meta.update(extra_meta)
    print(json.dumps({"event": "saved_calibration", **meta}, ensure_ascii=False, indent=2))


def build_c4(calib_size: int, seed: int, min_chars: int, max_chars: int, dataset_name: str, dataset_config: str) -> list[dict[str, str]]:
    """Build a C4 calibration set with streaming to avoid downloading the full corpus."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []

    # We sample from a shuffled streaming iterator when possible.  The small
    # buffer keeps memory low and still prevents taking the first N web pages.
    tried: list[str] = []
    dataset_attempts = []
    if dataset_name:
        dataset_attempts.append((dataset_name, dataset_config))
    # Common aliases across datasets versions/mirrors.
    dataset_attempts.extend([
        ("allenai/c4", "en"),
        ("c4", "en"),
    ])

    last_error: Exception | None = None
    stream = None
    for name, config in dataset_attempts:
        key = f"{name}/{config}"
        if key in tried:
            continue
        tried.append(key)
        try:
            ds = load_dataset(name, config, split="train", streaming=True)
            stream = ds.shuffle(seed=seed, buffer_size=10_000)
            print(f"[c4_stream] using {name} config={config}")
            break
        except Exception as exc:  # pragma: no cover - depends on HF mirror/network
            last_error = exc
            print(f"[warn] failed to open C4 stream {name}/{config}: {exc}")
    if stream is None:
        raise RuntimeError(
            "Could not open a C4 streaming dataset. Try checking HF_ENDPOINT/HF_TOKEN/network. "
            f"Last error: {last_error}"
        )

    seen = 0
    for ex in stream:
        seen += 1
        text = str(ex.get("text", "")).strip()
        text = " ".join(text.split())
        if len(text) < min_chars:
            continue
        if len(text) > max_chars:
            text = text[:max_chars]
        rows.append({"id": f"c4_{len(rows)}", "text": text, "kind": "c4_web_text"})
        if len(rows) >= calib_size:
            break
        if seen > max(200_000, calib_size * 5000):
            break
    if len(rows) < calib_size:
        raise RuntimeError(f"Only collected {len(rows)} C4 rows; expected {calib_size}.")
    rng.shuffle(rows)
    return rows[:calib_size]


def balanced_take_by_dataset_and_squad_label(items: list[dict[str, Any]], total: int, seed: int, randomize: bool) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    arc = [x for x in items if "arc" in x["dataset"]]
    squad_ans = [x for x in items if "squad" in x["dataset"] and int(x["gold_idx"]) == 0]
    squad_unans = [x for x in items if "squad" in x["dataset"] and int(x["gold_idx"]) == 1]
    if randomize:
        rng.shuffle(arc)
        rng.shuffle(squad_ans)
        rng.shuffle(squad_unans)
    n_arc = total // 2
    n_squad = total - n_arc
    n_ans = n_squad // 2
    n_unans = n_squad - n_ans
    selected = arc[:n_arc] + squad_ans[:n_ans] + squad_unans[:n_unans]
    # If a split is unexpectedly short, backfill from remaining candidates.
    if len(selected) < total:
        chosen_ids = {x["id"] for x in selected}
        rest = [x for x in items if x["id"] not in chosen_ids]
        if randomize:
            rng.shuffle(rest)
        selected.extend(rest[: total - len(selected)])
    rng.shuffle(selected)
    return selected[:total]


def build_task_balanced_random(
    *,
    candidate_dir: Path,
    datasets: list[str],
    calib_size: int,
    seed: int,
) -> list[dict[str, str]]:
    rows_by_dataset = load_candidate_rows(candidate_dir, datasets)
    items: list[dict[str, Any]] = []
    for dataset, rows in rows_by_dataset.items():
        for row in rows:
            items.append({
                "dataset": dataset,
                "id": str(row.get("id")),
                "row": row,
                "gold_idx": int(row.get("gold_idx", -1)),
            })
    selected = balanced_take_by_dataset_and_squad_label(items, calib_size, seed, randomize=True)
    out = []
    for i, item in enumerate(selected):
        out.append({
            "id": f"task_balanced_random_{i}_{item['id']}",
            "text": calibration_text_with_gold(item["row"]),
            "kind": f"task_balanced_random_{item['dataset']}",
            "source_id": item["id"],
        })
    return out


def build_uncertainty_only(
    *,
    candidate_dir: Path,
    pred_dir: Path,
    model_tag: str,
    datasets: list[str],
    calib_size: int,
    seed: int,
) -> list[dict[str, str]]:
    items = scored_candidates(candidate_dir=candidate_dir, pred_dir=pred_dir, model_tag=model_tag, datasets=datasets)
    items.sort(key=lambda x: (float(x["margin"]), -float(x["entropy"]), x["id"]))
    selected = balanced_take_by_dataset_and_squad_label(items, calib_size, seed, randomize=False)
    out = []
    for i, item in enumerate(selected):
        out.append({
            "id": f"uncertainty_only_{i}_{item['id']}",
            "text": calibration_text_with_gold(item["row"]),
            "kind": f"uncertainty_only_gold_anchor_{item['dataset']}",
            "source_id": item["id"],
            "margin": f"{float(item['margin']):.8f}",
            "entropy": f"{float(item['entropy']):.8f}",
        })
    return out


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, eps)


def greedy_kcenter(features: np.ndarray, k: int, seed: int) -> list[int]:
    """Cosine k-center over already-normalized feature rows."""
    n = features.shape[0]
    if n <= k:
        return list(range(n))
    rng = np.random.default_rng(seed)
    centroid = features.mean(axis=0, keepdims=True)
    centroid = l2_normalize(centroid)
    first = int(np.argmax((features @ centroid.T).reshape(-1)))
    selected = [first]
    # cosine distance = 1 - cosine similarity
    min_dist = 1.0 - (features @ features[first])
    for _ in range(1, k):
        # Deterministic small jitter avoids pathological ties without changing order much.
        idx = int(np.argmax(min_dist + rng.random(n) * 1e-9))
        selected.append(idx)
        new_dist = 1.0 - (features @ features[idx])
        min_dist = np.minimum(min_dist, new_dist)
    return selected


@torch.no_grad()
def extract_prompt_activations(
    *,
    model_id: str,
    rows: list[dict[str, Any]],
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    """Extract last-layer mean hidden states for candidate prompts.

    This is intentionally run on the full-precision model before GPTQ, making
    the baseline a true pre-quantization activation-space selection method.
    """
    loaded = load_model_and_tokenizer(model_id, "fp")
    model, tokenizer = loaded.model, loaded.tokenizer
    device = next(model.parameters()).device
    feats: list[np.ndarray] = []
    model.eval()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        texts = [str(r.get("prompt", "")) for r in chunk]
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True, use_cache=False)
        hidden = out.hidden_states[-1].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        feats.append(pooled.detach().cpu().numpy().astype("float32"))
        del out, hidden, mask, pooled, enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del model, tokenizer, loaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(feats, axis=0)


def select_kcenter_split(
    items: list[dict[str, Any]],
    features: np.ndarray,
    k: int,
    seed: int,
) -> list[dict[str, Any]]:
    if len(items) != features.shape[0]:
        raise ValueError("items/features length mismatch")
    features = l2_normalize(features.astype("float32"))

    def choose(mask: list[bool], kk: int, offset: int) -> list[int]:
        idxs = [i for i, m in enumerate(mask) if m]
        if kk <= 0 or not idxs:
            return []
        sub = features[idxs]
        chosen_local = greedy_kcenter(sub, min(kk, len(idxs)), seed + offset)
        return [idxs[j] for j in chosen_local]

    n_arc = k // 2
    n_squad = k - n_arc
    n_ans = n_squad // 2
    n_unans = n_squad - n_ans
    arc_mask = ["arc" in x["dataset"] for x in items]
    squad_ans_mask = ["squad" in x["dataset"] and int(x["gold_idx"]) == 0 for x in items]
    squad_unans_mask = ["squad" in x["dataset"] and int(x["gold_idx"]) == 1 for x in items]
    chosen = choose(arc_mask, n_arc, 11) + choose(squad_ans_mask, n_ans, 23) + choose(squad_unans_mask, n_unans, 37)
    if len(chosen) < k:
        chosen_set = set(chosen)
        rest = [i for i in range(len(items)) if i not in chosen_set]
        rest_features = features[rest]
        for j in greedy_kcenter(rest_features, min(k - len(chosen), len(rest)), seed + 101):
            chosen.append(rest[j])
    rng = random.Random(seed)
    selected = [items[i] for i in chosen[:k]]
    rng.shuffle(selected)
    return selected


def build_activation_kcenter(
    *,
    candidate_dir: Path,
    model_tag: str,
    model_id: str,
    datasets: list[str],
    calib_size: int,
    seed: int,
    batch_size: int,
    max_length: int,
    feature_cache_dir: Path,
) -> list[dict[str, str]]:
    rows_by_dataset = load_candidate_rows(candidate_dir, datasets)
    items: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    for dataset, rows in rows_by_dataset.items():
        for row in rows:
            items.append({
                "dataset": dataset,
                "id": str(row.get("id")),
                "row": row,
                "gold_idx": int(row.get("gold_idx", -1)),
            })
            raw_rows.append(row)
    feature_cache_dir.mkdir(parents=True, exist_ok=True)
    feat_path = feature_cache_dir / f"{model_tag}_prompt_activations_maxlen{max_length}.npy"
    if feat_path.exists():
        features = np.load(feat_path)
        if int(features.shape[0]) == len(raw_rows):
            print(f"[activation_features_cache_hit] {feat_path} shape={features.shape}")
        else:
            print(f"[activation_features_cache_stale] {feat_path} shape={features.shape} expected_n={len(raw_rows)}; recomputing")
            features = extract_prompt_activations(model_id=model_id, rows=raw_rows, batch_size=batch_size, max_length=max_length)
            np.save(feat_path, features)
            print(f"[activation_features_saved] {feat_path} shape={features.shape}")
    else:
        print(f"[activation_features_extract] model={model_tag} n={len(raw_rows)} max_length={max_length}")
        features = extract_prompt_activations(model_id=model_id, rows=raw_rows, batch_size=batch_size, max_length=max_length)
        np.save(feat_path, features)
        print(f"[activation_features_saved] {feat_path} shape={features.shape}")
    selected = select_kcenter_split(items, features, calib_size, seed)
    out = []
    for i, item in enumerate(selected):
        out.append({
            "id": f"activation_kcenter_{i}_{item['id']}",
            "text": calibration_text_with_gold(item["row"]),
            "kind": f"activation_kcenter_gold_anchor_{item['dataset']}",
            "source_id": item["id"],
            "feature_type": "last_layer_prompt_mean_hidden_state",
        })
    return out


SELF_CALIB_PROMPTS = [
    "Write a concise science multiple-choice question with four choices, then provide the correct answer letter and a one-sentence explanation.\n",
    "Create a short reading passage and one answerable question about it. Include the answer.\n",
    "Create a short reading passage and one unanswerable question about it. Explain that the answer is not in the passage.\n",
    "Write a tricky factual question where an assistant should be uncertain if evidence is insufficient. Provide a cautious answer.\n",
    "Write a compact commonsense multiple-choice question with four options and the correct answer.\n",
    "Write a short paragraph containing facts, then a question whose answer depends on one subtle detail. Include the answer.\n",
    "Write a short example where two answer choices are plausible but only one is supported. Explain the distinction.\n",
    "Generate a brief QA calibration example that emphasizes when not to guess.\n",
]


@torch.no_grad()
def build_selfcalib(
    *,
    model_id: str,
    model_tag: str,
    calib_size: int,
    seed: int,
    max_new_tokens: int,
    temperature: float,
) -> list[dict[str, str]]:
    torch.manual_seed(seed)
    random.seed(seed)
    loaded = load_model_and_tokenizer(model_id, "fp")
    model, tokenizer = loaded.model, loaded.tokenizer
    device = next(model.parameters()).device
    rows: list[dict[str, str]] = []
    i = 0
    # Multiple passes over templates with sampling.  Generation length is kept
    # short so this remains a calibration-data baseline rather than a new task.
    while len(rows) < calib_size:
        prompt = SELF_CALIB_PROMPTS[i % len(SELF_CALIB_PROMPTS)]
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        gen = model.generate(
            **enc,
            do_sample=True,
            temperature=max(0.05, temperature),
            top_p=0.95,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(gen[0], skip_special_tokens=True)
        text = " ".join(text.strip().split())
        if len(text) < 40:
            text = prompt.strip()
        rows.append({
            "id": f"selfcalib_{model_tag}_{len(rows)}",
            "text": text,
            "kind": "selfcalib_model_generated",
            "template_id": str(i % len(SELF_CALIB_PROMPTS)),
        })
        i += 1
        del enc, gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del model, tokenizer, loaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows[:calib_size]


def write_manifest(out_dir: Path, entries: list[dict[str, Any]]) -> None:
    write_jsonl(out_dir / "manifest.jsonl", entries)
    print(f"[saved_manifest] {out_dir / 'manifest.jsonl'} ({len(entries)} methods)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["global", "model", "all"], default="all")
    ap.add_argument("--candidate-dir", default="data/formal_boundary_candidates")
    ap.add_argument("--pred-dir", default="outputs/formal/boundary_candidate_preds")
    ap.add_argument("--out-dir", default="data/formal_dataselect_calibs")
    ap.add_argument("--model-tag", default="")
    ap.add_argument("--model-id", default="")
    ap.add_argument("--datasets", default="stage2_arc_train_boundary,stage2_squad_train_boundary")
    ap.add_argument("--calib-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--c4-dataset-name", default="allenai/c4")
    ap.add_argument("--c4-dataset-config", default="en")
    ap.add_argument("--c4-min-chars", type=int, default=256)
    ap.add_argument("--c4-max-chars", type=int, default=2048)
    ap.add_argument("--activation-batch-size", type=int, default=1)
    ap.add_argument("--activation-max-length", type=int, default=512)
    ap.add_argument("--selfcalib-max-new-tokens", type=int, default=128)
    ap.add_argument("--selfcalib-temperature", type=float, default=0.8)
    ap.add_argument("--skip-activation", action="store_true", help="build manifest without activation_kcenter, useful for debugging only")
    ap.add_argument("--skip-selfcalib", action="store_true", help="build manifest without selfcalib, useful for debugging only")
    args = ap.parse_args()

    candidate_dir = Path(args.candidate_dir)
    pred_dir = Path(args.pred_dir)
    out_root = Path(args.out_dir)
    global_dir = out_root / "global"
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    size = int(args.calib_size)

    if args.mode in {"global", "all"}:
        global_dir.mkdir(parents=True, exist_ok=True)
        c4_path = global_dir / f"calib_c4_s{size}.jsonl"
        if c4_path.exists():
            print(f"[skip_existing] {c4_path}")
        else:
            rows = build_c4(
                calib_size=size,
                seed=args.seed + 1,
                min_chars=args.c4_min_chars,
                max_chars=args.c4_max_chars,
                dataset_name=args.c4_dataset_name,
                dataset_config=args.c4_dataset_config,
            )
            summarize_and_write(c4_path, rows, {"method": f"c4_s{size}"})

        task_path = global_dir / f"calib_task_balanced_random_s{size}.jsonl"
        if task_path.exists():
            print(f"[skip_existing] {task_path}")
        else:
            rows = build_task_balanced_random(candidate_dir=candidate_dir, datasets=datasets, calib_size=size, seed=args.seed + 2)
            summarize_and_write(task_path, rows, {"method": f"task_balanced_random_s{size}"})

    if args.mode in {"model", "all"}:
        if not args.model_tag or not args.model_id:
            raise SystemExit("--model-tag and --model-id are required for --mode model/all model-specific baselines")
        model_dir = out_root / args.model_tag
        model_dir.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []

        global_methods = [
            (f"c4_s{size}", global_dir / f"calib_c4_s{size}.jsonl"),
            (f"task_balanced_random_s{size}", global_dir / f"calib_task_balanced_random_s{size}.jsonl"),
        ]
        for name, path in global_methods:
            if not path.exists():
                raise FileNotFoundError(f"Missing global calibration {path}; run --mode global first")
            entries.append({"name": name, "calib_file": str(path), "calib_size": size, "family": "global_dataselect"})

        unc_path = model_dir / f"calib_uncertainty_only_s{size}.jsonl"
        if unc_path.exists():
            print(f"[skip_existing] {unc_path}")
        else:
            rows = build_uncertainty_only(
                candidate_dir=candidate_dir,
                pred_dir=pred_dir,
                model_tag=args.model_tag,
                datasets=datasets,
                calib_size=size,
                seed=args.seed + 3,
            )
            summarize_and_write(unc_path, rows, {"method": f"uncertainty_only_s{size}", "model_tag": args.model_tag})
        entries.append({"name": f"uncertainty_only_s{size}", "calib_file": str(unc_path), "calib_size": size, "family": "model_uncertainty"})

        if not args.skip_activation:
            act_path = model_dir / f"calib_activation_kcenter_s{size}.jsonl"
            if act_path.exists():
                print(f"[skip_existing] {act_path}")
            else:
                rows = build_activation_kcenter(
                    candidate_dir=candidate_dir,
                    model_tag=args.model_tag,
                    model_id=args.model_id,
                    datasets=datasets,
                    calib_size=size,
                    seed=args.seed + 4,
                    batch_size=args.activation_batch_size,
                    max_length=args.activation_max_length,
                    feature_cache_dir=out_root / "feature_cache",
                )
                summarize_and_write(act_path, rows, {"method": f"activation_kcenter_s{size}", "model_tag": args.model_tag})
            entries.append({"name": f"activation_kcenter_s{size}", "calib_file": str(act_path), "calib_size": size, "family": "activation_kcenter"})

        if not args.skip_selfcalib:
            self_path = model_dir / f"calib_selfcalib_s{size}.jsonl"
            if self_path.exists():
                print(f"[skip_existing] {self_path}")
            else:
                rows = build_selfcalib(
                    model_id=args.model_id,
                    model_tag=args.model_tag,
                    calib_size=size,
                    seed=args.seed + 5,
                    max_new_tokens=args.selfcalib_max_new_tokens,
                    temperature=args.selfcalib_temperature,
                )
                summarize_and_write(self_path, rows, {"method": f"selfcalib_s{size}", "model_tag": args.model_tag})
            entries.append({"name": f"selfcalib_s{size}", "calib_file": str(self_path), "calib_size": size, "family": "selfcalib"})

        write_manifest(model_dir, entries)


if __name__ == "__main__":
    main()
