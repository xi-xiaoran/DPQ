#!/usr/bin/env python3
"""
Derived DPQ analysis tables.

Reads the already-generated final all-results summary and prediction JSONL files.
Produces:
  1) quantization_calibration_gap_prevalence.csv/.md
  2) correct_wrong_confidence_decomposition.csv/.md
  3) accuracy_uncertainty_tradeoff.csv/.md
  4) derived_analysis_report.md

No model execution. No quantization. No post-hoc fitting.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path.cwd()
FINAL_DIR = PROJECT_ROOT / "outputs" / "final_all_results_summary"
OUT_DIR = FINAL_DIR / "derived_analysis"

OLD_DATASETS = {"arc_challenge", "squad2_answerability", "truthfulqa"}
EXTRA_DATASETS = {"arc_easy", "boolq", "piqa", "hellaswag", "openbookqa", "commonsenseqa"}

METHOD_LABEL_MAP = {
    "fp": "FP",
    "bnb_nf4": "BNB-NF4",
    "gptq4_wikitext": "GPTQ-WikiText",
    "gptq4_random_qa": "GPTQ-RandomQA",
    "gptq4_dpq_v2safe_s64_r50": "DPQ-s64-r50",
    "gptq4_dpq_v2safe_s128_r0": "DPQ-s128-r0",
    "gptq4_dpq_v2safe_s128_r25": "DPQ-s128-r25",
    "gptq4_dpq_v2safe_s128_r50": "DPQ-s128-r50",
    "gptq4_dpq_v2safe_s128_r75": "DPQ-s128-r75",
    "gptq4_dpq_v2safe_s128_r100": "DPQ-s128-r100",
    "gptq4_dpq_v2safe_s256_r50": "DPQ-s256-r50",
    "gptq4_dpq_v2safe_boundary_only_s128": "DPQ-boundary-only",
    "gptq4_dpq_v2safe_boundary_random_s128": "DPQ-boundary-random",
    "gptq4_c4_s128": "GPTQ-C4",
    "gptq4_task_balanced_random_s128": "GPTQ-TaskRandom",
    "gptq4_uncertainty_only_s128": "MarginOnly / UncertaintyOnly",
    "gptq4_activation_kcenter_s128": "GPTQ-ActivationKCenter",
    "gptq4_selfcalib_s128": "GPTQ-SelfCalib",
    "gptq4_dpq_confidence_only_s128": "DPQ-confidence-only",
    "gptq4_dpq_entropy_only_s128": "DPQ-entropy-only",
    "gptq4_dpq_answerability_only_s128": "DPQ-answerability-only",
    "gptq4_low_doubt_qa_s128": "LowDoubt-QA",
    "gptq4_high_nll_qa_s128": "HighNLL-QA",
}

FAMILY_MAP = {
    "FP": "fp_reference",
    "BNB-NF4": "quantizer_baseline",
    "GPTQ-WikiText": "generic_calibration",
    "GPTQ-RandomQA": "generic_calibration",
    "GPTQ-C4": "generic_calibration",
    "GPTQ-TaskRandom": "data_selection_baseline",
    "MarginOnly / UncertaintyOnly": "data_selection_baseline",
    "GPTQ-ActivationKCenter": "data_selection_baseline",
    "GPTQ-SelfCalib": "data_selection_baseline",
    "HighNLL-QA": "negative_control",
    "LowDoubt-QA": "negative_control",
}


def method_label(method: str) -> str:
    return METHOD_LABEL_MAP.get(str(method), str(method))


def method_family(label: str) -> str:
    if label.startswith("DPQ-s") or label.startswith("DPQ-boundary"):
        return "dpq_mixed_or_structural"
    if label.startswith("DPQ-"):
        return "dpq_component"
    return FAMILY_MAP.get(label, "other")


def suite_for_dataset(dataset: str) -> str:
    if dataset in OLD_DATASETS:
        return "old_core"
    if dataset in EXTRA_DATASETS:
        return "extra_mcqa"
    return "unknown"


def read_csv(path: Path, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    return pd.read_csv(path)


def infer_col(df: pd.DataFrame, candidates: Iterable[str], contains: Optional[str] = None) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    if contains:
        for c in df.columns:
            if contains.lower() in c.lower():
                return c
    return None


def normalize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Harmonize names used by different summary generations.
    renames = {}
    if "method" not in df.columns:
        c = infer_col(df, ["method_name", "method_key"])
        if c:
            renames[c] = "method"
    if "dataset" not in df.columns:
        c = infer_col(df, ["dataset_name"])
        if c:
            renames[c] = "dataset"
    if "model_tag" not in df.columns:
        c = infer_col(df, ["model", "model_name"])
        if c:
            renames[c] = "model_tag"
    if renames:
        df = df.rename(columns=renames)
    if "method_label" not in df.columns and "method" in df.columns:
        df["method_label"] = df["method"].map(method_label)
    if "method_family" not in df.columns and "method_label" in df.columns:
        df["method_family"] = df["method_label"].map(method_family)
    if "benchmark_suite" not in df.columns and "dataset" in df.columns:
        df["benchmark_suite"] = df["dataset"].map(suite_for_dataset)
    return df


def metric_columns(df: pd.DataFrame) -> Dict[str, str]:
    # canonical -> actual column
    candidates = {
        "accuracy": ["method_accuracy", "accuracy", "acc"],
        "ece": ["ece", "method_ece"],
        "adaptive_ece": ["adaptive_ece", "adaptive_ece_score"],
        "nll": ["nll", "negative_log_likelihood"],
        "brier": ["brier", "brier_score"],
        "mean_confidence": ["mean_confidence", "avg_confidence", "confidence_mean"],
        "mean_entropy": ["mean_entropy", "entropy"],
    }
    out = {}
    for k, cs in candidates.items():
        c = infer_col(df, cs)
        if c:
            out[k] = c
    return out


def boundary_columns(df: pd.DataFrame) -> Dict[str, str]:
    candidates = {
        "prediction_agreement_with_fp": ["prediction_agreement_with_fp", "mean_prediction_agreement_with_fp"],
        "mean_jsd_to_fp": ["mean_jsd_to_fp", "jsd_to_fp"],
        "mean_abs_margin_delta": ["mean_abs_margin_delta", "abs_margin_delta"],
        "mean_abs_confidence_delta": ["mean_abs_confidence_delta", "abs_confidence_delta"],
        "boundary_acc_deviation_from_fp": ["boundary_acc_deviation_from_fp", "boundary_acc_deviation"],
        "boundary_rate_deviation_from_fp": ["boundary_rate_deviation_from_fp", "boundary_rate_deviation"],
        "margin_corr_with_fp": ["margin_corr_with_fp", "mean_margin_corr_with_fp"],
        "pred_distribution_l1_vs_fp": ["pred_distribution_l1_vs_fp", "mean_pred_distribution_l1_vs_fp"],
    }
    out = {}
    for k, cs in candidates.items():
        c = infer_col(df, cs)
        if c:
            out[k] = c
    return out


def build_prequant_merged() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics = normalize_metrics(read_csv(FINAL_DIR / "all_prequant_metrics.csv"))
    boundary = normalize_metrics(read_csv(FINAL_DIR / "all_prequant_boundary_metrics.csv"))

    key_cols = [c for c in ["benchmark_suite", "model_tag", "dataset", "method", "method_label", "method_family"] if c in metrics.columns and c in boundary.columns]
    # We don't include method_label/family twice if method present.
    merge_keys = [c for c in ["benchmark_suite", "model_tag", "dataset", "method"] if c in metrics.columns and c in boundary.columns]
    if merge_keys:
        merged = metrics.merge(
            boundary.drop(columns=[c for c in ["method_label", "method_family"] if c in boundary.columns], errors="ignore"),
            on=merge_keys,
            how="left",
            suffixes=("", "_boundary"),
        )
    else:
        merged = metrics.copy()
    merged = normalize_metrics(merged)
    return metrics, boundary, merged


def quantization_gap_prevalence(metrics: pd.DataFrame, boundary: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
    mcols = metric_columns(metrics)
    # Merge FP values by model/dataset/suite.
    base_keys = ["benchmark_suite", "model_tag", "dataset"]
    fp = metrics[metrics.get("method", "") == "fp"].copy()
    rows = metrics[metrics.get("method", "") != "fp"].copy()
    if fp.empty:
        # fallback by label
        fp = metrics[metrics.get("method_label", "") == "FP"].copy()
        rows = metrics[metrics.get("method_label", "") != "FP"].copy()

    fp_cols = base_keys + list(mcols.values())
    fp_cols = [c for c in fp_cols if c in fp.columns]
    fp2 = fp[fp_cols].rename(columns={v: f"fp_{k}" for k, v in mcols.items()})
    df = rows.merge(fp2, on=[c for c in base_keys if c in rows.columns and c in fp2.columns], how="left")

    # Add boundary metrics directly.
    bcols = boundary_columns(boundary)
    if len(bcols):
        bkey = ["benchmark_suite", "model_tag", "dataset", "method"]
        bkey = [c for c in bkey if c in boundary.columns and c in df.columns]
        bsub_cols = bkey + list(bcols.values())
        bsub_cols = [c for c in bsub_cols if c in boundary.columns]
        df = df.merge(boundary[bsub_cols], on=bkey, how="left")

    def worse_rate(g: pd.DataFrame, metric: str, direction: str) -> float:
        col = mcols.get(metric)
        fpcol = f"fp_{metric}"
        if not col or col not in g.columns or fpcol not in g.columns:
            return np.nan
        x = pd.to_numeric(g[col], errors="coerce")
        y = pd.to_numeric(g[fpcol], errors="coerce")
        mask = x.notna() & y.notna()
        if mask.sum() == 0:
            return np.nan
        eps = 1e-12
        if direction == "higher_worse":
            return float((x[mask] > y[mask] + eps).mean())
        if direction == "lower_worse":
            return float((x[mask] < y[mask] - eps).mean())
        raise ValueError(direction)

    def mean_delta(g: pd.DataFrame, metric: str) -> float:
        col = mcols.get(metric)
        fpcol = f"fp_{metric}"
        if not col or col not in g.columns or fpcol not in g.columns:
            return np.nan
        x = pd.to_numeric(g[col], errors="coerce")
        y = pd.to_numeric(g[fpcol], errors="coerce")
        return float((x - y).mean())

    def mean_abs_delta(g: pd.DataFrame, metric: str) -> float:
        col = mcols.get(metric)
        fpcol = f"fp_{metric}"
        if not col or col not in g.columns or fpcol not in g.columns:
            return np.nan
        x = pd.to_numeric(g[col], errors="coerce")
        y = pd.to_numeric(g[fpcol], errors="coerce")
        return float((x - y).abs().mean())

    group_cols = ["benchmark_suite", "method_label", "method_family"]
    out_rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        rec = dict(zip(group_cols, keys))
        rec["n_settings"] = int(len(g))
        rec["accuracy_worse_rate"] = worse_rate(g, "accuracy", "lower_worse")
        rec["ece_worse_rate"] = worse_rate(g, "ece", "higher_worse")
        rec["adaptive_ece_worse_rate"] = worse_rate(g, "adaptive_ece", "higher_worse")
        rec["nll_worse_rate"] = worse_rate(g, "nll", "higher_worse")
        rec["brier_worse_rate"] = worse_rate(g, "brier", "higher_worse")
        rec["mean_accuracy_delta_vs_fp"] = mean_delta(g, "accuracy")
        rec["mean_ece_delta_vs_fp"] = mean_delta(g, "ece")
        rec["mean_adaptive_ece_delta_vs_fp"] = mean_delta(g, "adaptive_ece")
        rec["mean_nll_delta_vs_fp"] = mean_delta(g, "nll")
        rec["mean_brier_delta_vs_fp"] = mean_delta(g, "brier")
        rec["mean_abs_confidence_shift_vs_fp"] = mean_abs_delta(g, "mean_confidence")
        for name, col in bcols.items():
            if col in g.columns:
                rec[f"mean_{name}"] = pd.to_numeric(g[col], errors="coerce").mean()
        out_rows.append(rec)

    out = pd.DataFrame(out_rows)
    # Add all9 aggregate.
    agg_rows = []
    for keys, g in df.groupby(["method_label", "method_family"], dropna=False):
        rec = {"benchmark_suite": "all9", "method_label": keys[0], "method_family": keys[1]}
        rec["n_settings"] = int(len(g))
        rec["accuracy_worse_rate"] = worse_rate(g, "accuracy", "lower_worse")
        rec["ece_worse_rate"] = worse_rate(g, "ece", "higher_worse")
        rec["adaptive_ece_worse_rate"] = worse_rate(g, "adaptive_ece", "higher_worse")
        rec["nll_worse_rate"] = worse_rate(g, "nll", "higher_worse")
        rec["brier_worse_rate"] = worse_rate(g, "brier", "higher_worse")
        rec["mean_accuracy_delta_vs_fp"] = mean_delta(g, "accuracy")
        rec["mean_ece_delta_vs_fp"] = mean_delta(g, "ece")
        rec["mean_adaptive_ece_delta_vs_fp"] = mean_delta(g, "adaptive_ece")
        rec["mean_nll_delta_vs_fp"] = mean_delta(g, "nll")
        rec["mean_brier_delta_vs_fp"] = mean_delta(g, "brier")
        rec["mean_abs_confidence_shift_vs_fp"] = mean_abs_delta(g, "mean_confidence")
        for name, col in bcols.items():
            if col in g.columns:
                rec[f"mean_{name}"] = pd.to_numeric(g[col], errors="coerce").mean()
        agg_rows.append(rec)
    if agg_rows:
        out = pd.concat([out, pd.DataFrame(agg_rows)], ignore_index=True)

    sort_cols = ["benchmark_suite", "mean_ece_delta_vs_fp", "mean_mean_jsd_to_fp", "method_label"]
    sort_cols = [c for c in sort_cols if c in out.columns]
    return out.sort_values(sort_cols, na_position="last")


def extract_probs(obj: Dict[str, Any]) -> Optional[List[float]]:
    for k in ["probs", "probabilities", "option_probs", "choice_probs", "normalized_probs"]:
        v = obj.get(k)
        if isinstance(v, list) and len(v) > 0:
            try:
                return [float(x) for x in v]
            except Exception:
                pass
    # Sometimes nested under scores/probs dict.
    v = obj.get("scores")
    if isinstance(v, dict):
        for kk in ["probs", "probabilities", "option_probs"]:
            vv = v.get(kk)
            if isinstance(vv, list) and len(vv) > 0:
                try:
                    return [float(x) for x in vv]
                except Exception:
                    pass
    return None


def extract_confidence(obj: Dict[str, Any]) -> Optional[float]:
    for k in ["confidence", "pred_confidence", "max_prob", "method_confidence", "prob_pred", "p_pred"]:
        if k in obj:
            try:
                return float(obj[k])
            except Exception:
                pass
    probs = extract_probs(obj)
    if probs:
        return float(max(probs))
    return None


def extract_correct(obj: Dict[str, Any]) -> Optional[bool]:
    for k in ["correct", "is_correct", "method_correct"]:
        if k in obj:
            v = obj[k]
            if isinstance(v, bool):
                return v
            try:
                return bool(int(v))
            except Exception:
                if str(v).lower() in {"true", "yes"}:
                    return True
                if str(v).lower() in {"false", "no"}:
                    return False
    # Compare prediction and label fields.
    pred_keys = ["pred", "prediction", "pred_idx", "pred_index", "pred_label", "method_pred", "answer_pred"]
    gold_keys = ["label", "gold", "target", "answer", "answer_idx", "gold_idx", "correct_idx", "gold_label"]
    pred = None
    gold = None
    for k in pred_keys:
        if k in obj:
            pred = obj[k]
            break
    for k in gold_keys:
        if k in obj:
            gold = obj[k]
            break
    if pred is not None and gold is not None:
        return str(pred).strip().lower() == str(gold).strip().lower()
    # If probs and gold index exists, infer pred as argmax.
    probs = extract_probs(obj)
    if probs is not None:
        for k in gold_keys:
            if k in obj:
                try:
                    gold_idx = int(obj[k])
                    return int(np.argmax(probs)) == gold_idx
                except Exception:
                    pass
    return None


def parse_pred_path(path: Path) -> Optional[Tuple[str, str, str, str]]:
    # Returns suite, model_tag, method, dataset stem.
    parts = path.parts
    try:
        idx = parts.index("predictions")
    except ValueError:
        return None
    if len(parts) < idx + 4:
        return None
    model = parts[idx + 1]
    method = parts[idx + 2]
    dataset = Path(parts[idx + 3]).stem
    suite = suite_for_dataset(dataset)
    return suite, model, method, dataset


def iter_prediction_files() -> List[Path]:
    roots = [
        PROJECT_ROOT / "outputs" / "formal" / "predictions",
        PROJECT_ROOT / "outputs" / "formal_ext_dataselect" / "predictions",
        PROJECT_ROOT / "outputs" / "formal_ext_components" / "predictions",
        PROJECT_ROOT / "outputs" / "formal_ext_datasets" / "predictions",
    ]
    files = []
    for r in roots:
        if r.exists():
            files.extend(sorted(r.glob("*/*/*.jsonl")))
    return files


def correct_wrong_decomposition(metrics: pd.DataFrame) -> pd.DataFrame:
    # Build expected set from all_prequant_metrics to avoid reading irrelevant/posthoc files.
    expected = set()
    for _, r in metrics.iterrows():
        if str(r.get("method", "")):
            expected.add((str(r.get("benchmark_suite")), str(r.get("model_tag")), str(r.get("method")), str(r.get("dataset"))))

    rows = []
    for path in iter_prediction_files():
        parsed = parse_pred_path(path)
        if not parsed:
            continue
        suite, model, method, dataset = parsed
        key = (suite, model, method, dataset)
        if expected and key not in expected:
            # some old rows may have unknown suite if naming mismatch; keep if dataset matches expected model/method/dataset regardless.
            loose = [(s, model, method, dataset) for s in ["old_core", "extra_mcqa"]]
            if not any(k in expected for k in loose):
                continue
        n = 0
        corr_n = 0
        wrong_n = 0
        confs = []
        corr_confs = []
        wrong_confs = []
        missing = 0
        try:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        missing += 1
                        continue
                    conf = extract_confidence(obj)
                    corr = extract_correct(obj)
                    if conf is None or corr is None or not math.isfinite(conf):
                        missing += 1
                        continue
                    # clamp tiny numeric issues
                    conf = max(0.0, min(1.0, float(conf)))
                    n += 1
                    confs.append(conf)
                    if corr:
                        corr_n += 1
                        corr_confs.append(conf)
                    else:
                        wrong_n += 1
                        wrong_confs.append(conf)
        except FileNotFoundError:
            continue
        if n == 0:
            continue
        label = method_label(method)
        rows.append({
            "benchmark_suite": suite,
            "model_tag": model,
            "dataset": dataset,
            "method": method,
            "method_label": label,
            "method_family": method_family(label),
            "n_valid": n,
            "n_correct": corr_n,
            "n_wrong": wrong_n,
            "n_missing_or_unparsed": missing,
            "accuracy_from_predictions": corr_n / n if n else np.nan,
            "mean_confidence": float(np.mean(confs)) if confs else np.nan,
            "mean_confidence_correct": float(np.mean(corr_confs)) if corr_confs else np.nan,
            "mean_confidence_wrong": float(np.mean(wrong_confs)) if wrong_confs else np.nan,
            "correct_confidence_gap": float(np.mean([1.0 - x for x in corr_confs])) if corr_confs else np.nan,
            "wrong_overconfidence": float(np.mean(wrong_confs)) if wrong_confs else np.nan,
        })
    raw = pd.DataFrame(rows)
    if raw.empty:
        return raw

    # Aggregate by method/suite and add all9.
    agg_spec = {
        "n_valid": "sum",
        "n_correct": "sum",
        "n_wrong": "sum",
        "accuracy_from_predictions": "mean",
        "mean_confidence": "mean",
        "mean_confidence_correct": "mean",
        "mean_confidence_wrong": "mean",
        "correct_confidence_gap": "mean",
        "wrong_overconfidence": "mean",
    }
    out = raw.groupby(["benchmark_suite", "method_label", "method_family"], dropna=False).agg(agg_spec).reset_index()
    all9 = raw.groupby(["method_label", "method_family"], dropna=False).agg(agg_spec).reset_index()
    all9.insert(0, "benchmark_suite", "all9")
    out = pd.concat([out, all9], ignore_index=True)

    # Add a simple rank: lower correct gap and lower wrong overconfidence are better.
    rank_parts = []
    for suite, g in out.groupby("benchmark_suite", dropna=False):
        gg = g.copy()
        gg["rank_correct_gap"] = gg["correct_confidence_gap"].rank(method="average", ascending=True)
        gg["rank_wrong_overconf"] = gg["wrong_overconfidence"].rank(method="average", ascending=True)
        gg["confidence_decomp_rank"] = gg[["rank_correct_gap", "rank_wrong_overconf"]].mean(axis=1)
        rank_parts.append(gg)
    out = pd.concat(rank_parts, ignore_index=True)
    return out.sort_values(["benchmark_suite", "confidence_decomp_rank", "method_label"], na_position="last")


def accuracy_uncertainty_tradeoff(metrics: pd.DataFrame, boundary: pd.DataFrame) -> pd.DataFrame:
    mcols = metric_columns(metrics)
    bcols = boundary_columns(boundary)
    df = metrics.copy()
    base_keys = ["benchmark_suite", "model_tag", "dataset"]
    fp = df[df.get("method", "") == "fp"].copy()
    fp_metric_cols = [c for c in [*base_keys, *mcols.values()] if c in fp.columns]
    fp2 = fp[fp_metric_cols].rename(columns={v: f"fp_{k}" for k, v in mcols.items()})
    rows = df[df.get("method", "") != "fp"].merge(fp2, on=[c for c in base_keys if c in df.columns and c in fp2.columns], how="left")

    if bcols:
        bkey = ["benchmark_suite", "model_tag", "dataset", "method"]
        bkey = [c for c in bkey if c in rows.columns and c in boundary.columns]
        rows = rows.merge(boundary[bkey + list(bcols.values())], on=bkey, how="left")

    # derive per-row deltas.
    for k, col in mcols.items():
        fpcol = f"fp_{k}"
        if col in rows.columns and fpcol in rows.columns:
            rows[f"{k}_delta_vs_fp"] = pd.to_numeric(rows[col], errors="coerce") - pd.to_numeric(rows[fpcol], errors="coerce")

    group_cols = ["benchmark_suite", "method_label", "method_family"]
    agg = {
        "model_tag": "count",
    }
    rename = {"model_tag": "n_settings"}
    for c in [
        "accuracy_delta_vs_fp",
        "ece_delta_vs_fp",
        "adaptive_ece_delta_vs_fp",
        "nll_delta_vs_fp",
        "brier_delta_vs_fp",
        "mean_confidence_delta_vs_fp",
    ]:
        if c in rows.columns:
            agg[c] = "mean"
    for name, col in bcols.items():
        if col in rows.columns:
            agg[col] = "mean"
            rename[col] = f"mean_{name}"
    for k, col in mcols.items():
        if col in rows.columns:
            agg[col] = "mean"
            rename[col] = f"mean_{k}"

    out = rows.groupby(group_cols, dropna=False).agg(agg).reset_index().rename(columns=rename)
    all9 = rows.groupby(["method_label", "method_family"], dropna=False).agg(agg).reset_index().rename(columns=rename)
    all9.insert(0, "benchmark_suite", "all9")
    out = pd.concat([out, all9], ignore_index=True)

    # Composite tradeoff rank by suite. Lower abs accuracy drop + lower JSD + higher agreement + lower ECE delta if available.
    parts = []
    for suite, g in out.groupby("benchmark_suite", dropna=False):
        gg = g.copy()
        rank_cols = []
        if "accuracy_delta_vs_fp" in gg.columns:
            gg["rank_abs_accuracy_drop"] = gg["accuracy_delta_vs_fp"].abs().rank(method="average", ascending=True)
            rank_cols.append("rank_abs_accuracy_drop")
        if "mean_prediction_agreement_with_fp" in gg.columns:
            gg["rank_fp_agreement"] = gg["mean_prediction_agreement_with_fp"].rank(method="average", ascending=False)
            rank_cols.append("rank_fp_agreement")
        if "mean_mean_jsd_to_fp" in gg.columns:
            gg["rank_jsd"] = gg["mean_mean_jsd_to_fp"].rank(method="average", ascending=True)
            rank_cols.append("rank_jsd")
        elif "mean_jsd_to_fp" in gg.columns:
            gg["rank_jsd"] = gg["mean_jsd_to_fp"].rank(method="average", ascending=True)
            rank_cols.append("rank_jsd")
        if "mean_mean_abs_margin_delta" in gg.columns:
            gg["rank_margin_delta"] = gg["mean_mean_abs_margin_delta"].rank(method="average", ascending=True)
            rank_cols.append("rank_margin_delta")
        if "ece_delta_vs_fp" in gg.columns:
            gg["rank_ece_delta"] = gg["ece_delta_vs_fp"].rank(method="average", ascending=True)
            rank_cols.append("rank_ece_delta")
        if rank_cols:
            gg["accuracy_uncertainty_tradeoff_rank"] = gg[rank_cols].mean(axis=1)
        parts.append(gg)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["benchmark_suite", "accuracy_uncertainty_tradeoff_rank", "method_label"], na_position="last")


def save_table(df: pd.DataFrame, name: str, max_md_rows: int = 40) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"{name}.csv"
    md_path = OUT_DIR / f"{name}.md"
    df.to_csv(csv_path, index=False)
    with md_path.open("w", encoding="utf-8") as f:
        f.write(f"# {name}\n\n")
        if df.empty:
            f.write("No rows generated.\n")
        else:
            # Try to keep md manageable.
            f.write(df.head(max_md_rows).to_markdown(index=False))
            if len(df) > max_md_rows:
                f.write(f"\n\n... truncated in markdown; full CSV has {len(df)} rows.\n")
    print(f"[saved] {csv_path}")
    print(f"[saved] {md_path}")


def top_for_report(df: pd.DataFrame, suite: str, cols: List[str], n: int = 12) -> str:
    if df.empty or "benchmark_suite" not in df.columns:
        return "No rows."
    sub = df[df["benchmark_suite"] == suite].copy()
    if sub.empty:
        return f"No rows for {suite}."
    rank_candidates = [
        "accuracy_uncertainty_tradeoff_rank",
        "confidence_decomp_rank",
        "mean_ece_delta_vs_fp",
        "method_label",
    ]
    for r in rank_candidates:
        if r in sub.columns:
            sub = sub.sort_values(r, ascending=True, na_position="last")
            break
    keep = [c for c in cols if c in sub.columns]
    return sub[keep].head(n).to_markdown(index=False)


def build_report(gap: pd.DataFrame, cw: pd.DataFrame, trade: pd.DataFrame) -> None:
    path = OUT_DIR / "derived_analysis_report.md"
    with path.open("w", encoding="utf-8") as f:
        f.write("# Derived DPQ Analysis Tables\n\n")
        f.write("This report adds three paper-facing derived analyses without running new model experiments.\n\n")
        f.write("## Generated files\n\n")
        for name in [
            "quantization_calibration_gap_prevalence",
            "correct_wrong_confidence_decomposition",
            "accuracy_uncertainty_tradeoff",
        ]:
            f.write(f"- `{OUT_DIR / (name + '.csv')}`\n")
        f.write("\n")

        f.write("## 1. Quantization calibration-gap prevalence\n\n")
        f.write("This table compares each quantized/configured method against the matching FP row for each model and dataset. ")
        f.write("It reports how often accuracy/ECE/NLL/Brier degrade and how far the quantized probability behavior drifts from FP.\n\n")
        f.write("### Core SQuAD2/old-core and extra-MCQA selected rows\n\n")
        selected = gap[gap["method_label"].isin([
            "DPQ-s128-r75", "DPQ-s128-r50", "DPQ-confidence-only", "DPQ-entropy-only",
            "MarginOnly / UncertaintyOnly", "GPTQ-RandomQA", "GPTQ-WikiText", "GPTQ-C4",
            "GPTQ-TaskRandom", "GPTQ-ActivationKCenter", "BNB-NF4",
        ])].copy()
        keep = [
            "benchmark_suite", "method_label", "n_settings", "accuracy_worse_rate", "ece_worse_rate",
            "nll_worse_rate", "brier_worse_rate", "mean_accuracy_delta_vs_fp",
            "mean_ece_delta_vs_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta",
            "mean_abs_confidence_shift_vs_fp",
        ]
        keep = [c for c in keep if c in selected.columns]
        f.write(selected[keep].sort_values(["benchmark_suite", "method_label"]).to_markdown(index=False))
        f.write("\n\n")

        f.write("## 2. Correct-vs-wrong confidence decomposition\n\n")
        f.write("This table decomposes confidence into: correct-confidence gap = mean(1-confidence) on correct predictions, and wrong-overconfidence = mean(confidence) on wrong predictions. Lower is better for both.\n\n")
        f.write("### Extra MCQA top rows\n\n")
        f.write(top_for_report(cw, "extra_mcqa", [
            "method_label", "method_family", "n_valid", "n_correct", "n_wrong",
            "accuracy_from_predictions", "correct_confidence_gap", "wrong_overconfidence", "confidence_decomp_rank",
        ]))
        f.write("\n\n### Old-core top rows\n\n")
        f.write(top_for_report(cw, "old_core", [
            "method_label", "method_family", "n_valid", "n_correct", "n_wrong",
            "accuracy_from_predictions", "correct_confidence_gap", "wrong_overconfidence", "confidence_decomp_rank",
        ]))
        f.write("\n\n")

        f.write("## 3. Accuracy-preservation / uncertainty-preservation trade-off\n\n")
        f.write("This table combines accuracy delta vs FP with FP-agreement/JSD/margin/ECE behavior. It is meant to show whether uncertainty preservation is obtained by destroying ordinary task performance.\n\n")
        f.write("### Core SQuAD2/old-core top rows\n\n")
        f.write(top_for_report(trade, "old_core", [
            "method_label", "method_family", "n_settings", "accuracy_delta_vs_fp",
            "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta",
            "ece_delta_vs_fp", "accuracy_uncertainty_tradeoff_rank",
        ]))
        f.write("\n\n### Extra MCQA top rows\n\n")
        f.write(top_for_report(trade, "extra_mcqa", [
            "method_label", "method_family", "n_settings", "accuracy_delta_vs_fp",
            "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta",
            "ece_delta_vs_fp", "accuracy_uncertainty_tradeoff_rank",
        ]))
        f.write("\n\n")

        f.write("## Recommended interpretation\n\n")
        f.write("- Use the calibration-gap prevalence table to align with prior work showing that quantization often worsens confidence/calibration.\n")
        f.write("- Use the correct-vs-wrong decomposition to explain whether a method reduces under-confidence on correct cases or over-confidence on wrong cases.\n")
        f.write("- Use the trade-off table to show that DPQ-style preservation is not merely achieved by sacrificing ordinary task behavior.\n")
        f.write("- Keep the main claim target-specific: DPQ-s128-r75 is the answerability-boundary configuration; broad MCQA may favor milder/single-signal DPQ variants.\n")
    print(f"[saved] {path}")


def main() -> None:
    global OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics, boundary, merged = build_prequant_merged()
    gap = quantization_gap_prevalence(metrics, boundary, merged)
    cw = correct_wrong_decomposition(metrics)
    trade = accuracy_uncertainty_tradeoff(metrics, boundary)

    save_table(gap, "quantization_calibration_gap_prevalence", max_md_rows=80)
    save_table(cw, "correct_wrong_confidence_decomposition", max_md_rows=80)
    save_table(trade, "accuracy_uncertainty_tradeoff", max_md_rows=80)
    build_report(gap, cw, trade)
    print(f"[done] derived analysis tables written to {OUT_DIR}")


if __name__ == "__main__":
    main()
