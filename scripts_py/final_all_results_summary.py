#!/usr/bin/env python3
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

FORMAL_MODELS = [
    "qwen25_05b",
    "qwen25_1p5b",
    "qwen25_3b",
    "qwen25_7b",
    "llama32_1b_instruct",
    "llama32_3b_instruct",
    "llama31_8b_instruct",
    "mistral7b_v03",
]
OLD_DATASETS = ["arc_challenge", "squad2_answerability", "truthfulqa"]
EXTRA_DATASETS = ["arc_easy", "boolq", "piqa", "hellaswag", "openbookqa", "commonsenseqa"]
ALL_DATASETS = OLD_DATASETS + EXTRA_DATASETS

METHOD_LABELS = {
    "fp": "FP",
    "bnb_nf4": "BNB-NF4",
    "gptq4_wikitext": "GPTQ-WikiText",
    "gptq4_random_qa": "GPTQ-RandomQA",
    "gptq4_c4_s128": "GPTQ-C4",
    "gptq4_task_balanced_random_s128": "GPTQ-TaskRandom",
    "gptq4_uncertainty_only_s128": "MarginOnly / UncertaintyOnly",
    "gptq4_activation_kcenter_s128": "GPTQ-ActivationKCenter",
    "gptq4_selfcalib_s128": "GPTQ-SelfCalib",
    "gptq4_dpq_v2safe_s64_r50": "DPQ-s64-r50",
    "gptq4_dpq_v2safe_s128_r0": "DPQ-s128-r0",
    "gptq4_dpq_v2safe_s128_r25": "DPQ-s128-r25",
    "gptq4_dpq_v2safe_s128_r50": "DPQ-s128-r50",
    "gptq4_dpq_v2safe_s128_r75": "DPQ-s128-r75",
    "gptq4_dpq_v2safe_s128_r100": "DPQ-s128-r100",
    "gptq4_dpq_v2safe_s256_r50": "DPQ-s256-r50",
    "gptq4_dpq_v2safe_boundary_only_s128": "DPQ-boundary-only",
    "gptq4_dpq_v2safe_boundary_random_s128": "DPQ-boundary-random",
    "gptq4_dpq_confidence_only_s128": "DPQ-confidence-only",
    "gptq4_dpq_entropy_only_s128": "DPQ-entropy-only",
    "gptq4_dpq_answerability_only_s128": "DPQ-answerability-only",
    "gptq4_low_doubt_qa_s128": "LowDoubt-QA",
    "gptq4_high_nll_qa_s128": "HighNLL-QA",
}

REFERENCE = ["fp"]
BNB = ["bnb_nf4"]
GENERIC = ["gptq4_wikitext", "gptq4_random_qa"]
DATASELECT = [
    "gptq4_c4_s128",
    "gptq4_task_balanced_random_s128",
    "gptq4_uncertainty_only_s128",
    "gptq4_activation_kcenter_s128",
    "gptq4_selfcalib_s128",
]
DPQ_RATIO = [
    "gptq4_dpq_v2safe_s128_r0",
    "gptq4_dpq_v2safe_s128_r25",
    "gptq4_dpq_v2safe_s128_r50",
    "gptq4_dpq_v2safe_s128_r75",
    "gptq4_dpq_v2safe_s128_r100",
]
DPQ_SIZE = [
    "gptq4_dpq_v2safe_s64_r50",
    "gptq4_dpq_v2safe_s128_r50",
    "gptq4_dpq_v2safe_s256_r50",
]
DPQ_BOUNDARY = [
    "gptq4_dpq_v2safe_boundary_only_s128",
    "gptq4_dpq_v2safe_boundary_random_s128",
]
COMPONENT = [
    "gptq4_dpq_confidence_only_s128",
    "gptq4_dpq_entropy_only_s128",
    "gptq4_dpq_answerability_only_s128",
]
NEG_CONTROLS = ["gptq4_low_doubt_qa_s128", "gptq4_high_nll_qa_s128"]
MAIN_METHODS = sorted(set(BNB + GENERIC + DATASELECT + DPQ_RATIO + DPQ_SIZE + DPQ_BOUNDARY + COMPONENT + NEG_CONTROLS))
ALL_PREQUANT_METHODS = REFERENCE + MAIN_METHODS
PRIMARY_DPQ = "gptq4_dpq_v2safe_s128_r75"

LOWER_BETTER = {
    "accuracy_drop_vs_fp",
    "accuracy_delta_abs",
    "ece",
    "adaptive_ece",
    "nll",
    "brier",
    "aurc",
    "jsd_to_fp",
    "mean_jsd_to_fp",
    "confidence_shift_to_fp_abs",
    "mean_abs_confidence_delta",
    "mean_abs_margin_delta",
    "boundary_acc_deviation_from_fp",
    "boundary_rate_deviation_from_fp",
    "pred_distribution_l1_vs_fp",
    "unknown_false_answer_rate",
    "unknown_overconfidence_rate_0p8",
}
HIGHER_BETTER = {
    "accuracy",
    "method_accuracy",
    "prediction_agreement_with_fp",
    "correctness_agreement_with_fp",
    "margin_corr_with_fp",
    "error_auroc",
    "error_auprc",
}
GENERAL_PRES_METRICS = [
    "prediction_agreement_with_fp",
    "mean_jsd_to_fp",
    "mean_abs_confidence_delta",
    "mean_abs_margin_delta",
    "pred_distribution_l1_vs_fp",
    "accuracy_delta_abs",
    "margin_corr_with_fp",
]


def read_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as e:
            print(f"[warn] failed to read {path}: {e}")
    return pd.DataFrame()


def read_first(paths: Iterable[Path]) -> tuple[pd.DataFrame, str]:
    for p in paths:
        df = read_csv(p)
        if not df.empty:
            return df, str(p)
    return pd.DataFrame(), ""


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[saved] {path}")


def fmt(x: Any) -> str:
    if pd.isna(x):
        return ""
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            return ""
        return f"{float(x):.4f}"
    return str(x)


def md_table(df: pd.DataFrame, cols: list[str], max_rows: int | None = None) -> str:
    cols = [c for c in cols if c in df.columns]
    if df.empty or not cols:
        return "No rows."
    show = df.copy()
    if max_rows is not None:
        show = show.head(max_rows)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in show[cols].iterrows():
        lines.append("| " + " | ".join(fmt(row.get(c)) for c in cols) + " |")
    if max_rows is not None and len(df) > max_rows:
        lines.append(f"\n_Showing {max_rows} of {len(df)} rows; see CSV for full table._")
    return "\n".join(lines)


def method_label(m: str) -> str:
    return METHOD_LABELS.get(str(m), str(m))


def method_family(m: str) -> str:
    m = str(m)
    if m == "fp":
        return "reference"
    if m == "bnb_nf4":
        return "quantizer_baseline"
    if m in GENERIC:
        return "generic_calibration"
    if m in DATASELECT:
        return "data_selection_baseline"
    if m in DPQ_RATIO or m in DPQ_SIZE or m in DPQ_BOUNDARY:
        return "dpq_mixed_or_structural"
    if m in COMPONENT:
        return "dpq_component"
    if m in NEG_CONTROLS:
        return "negative_control"
    return "other"


def add_info(df: pd.DataFrame, suite: str | None = None, source: str | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if suite is not None:
        out["benchmark_suite"] = suite
    if source is not None:
        out["source_file_group"] = source
    if "method" in out.columns:
        out["method_label"] = out["method"].astype(str).map(method_label)
        out["method_family"] = out["method"].astype(str).map(method_family)
    if "accuracy_delta_method_minus_fp" in out.columns:
        out["accuracy_delta_abs"] = out["accuracy_delta_method_minus_fp"].abs()
    elif "accuracy_drop_vs_fp" in out.columns:
        out["accuracy_delta_abs"] = out["accuracy_drop_vs_fp"].abs()
    if "confidence_shift_to_fp" in out.columns and "confidence_shift_to_fp_abs" not in out.columns:
        out["confidence_shift_to_fp_abs"] = out["confidence_shift_to_fp"].abs()
    if "jsd_to_fp" in out.columns and "mean_jsd_to_fp" not in out.columns:
        out["mean_jsd_to_fp"] = out["jsd_to_fp"]
    return out


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    keys = [c for c in ["benchmark_suite", "model_tag", "dataset", "method"] if c in df.columns]
    if len(keys) >= 4:
        return df.drop_duplicates(keys, keep="first")
    keys = [c for c in ["model_tag", "dataset", "method"] if c in df.columns]
    if len(keys) >= 3:
        return df.drop_duplicates(keys, keep="first")
    return df


def rank_within(df: pd.DataFrame, group_cols: list[str], metrics: list[str], prefix: str) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    rank_cols = []
    for m in metrics:
        if m not in out.columns:
            continue
        if m in LOWER_BETTER:
            ascending = True
        elif m in HIGHER_BETTER:
            ascending = False
        else:
            continue
        r = f"{prefix}_{m}_rank"
        out[r] = out.groupby(group_cols, dropna=False)[m].rank(method="average", ascending=ascending, na_option="bottom")
        rank_cols.append(r)
    out[f"{prefix}_mean_rank"] = out[rank_cols].mean(axis=1) if rank_cols else np.nan
    return out


def summarize_ranked(df: pd.DataFrame, rank_col: str, group_name: str) -> pd.DataFrame:
    if df.empty or "method" not in df.columns:
        return pd.DataFrame()
    rows = []
    for method, g in df.groupby("method", sort=False):
        row: dict[str, Any] = {
            "method": method,
            "method_label": method_label(method),
            "method_family": method_family(method),
            "n_rows": int(len(g)),
            f"mean_{group_name}_rank": float(g[rank_col].mean()) if rank_col in g else np.nan,
            f"median_{group_name}_rank": float(g[rank_col].median()) if rank_col in g else np.nan,
            "top1_count": int((g[rank_col] <= 1.000001).sum()) if rank_col in g else 0,
            "top2_count": int((g[rank_col] <= 2.000001).sum()) if rank_col in g else 0,
            "top5_count": int((g[rank_col] <= 5.000001).sum()) if rank_col in g else 0,
        }
        for col in [
            "method_accuracy", "prediction_agreement_with_fp", "mean_jsd_to_fp",
            "mean_abs_confidence_delta", "mean_abs_margin_delta", "pred_distribution_l1_vs_fp",
            "accuracy_delta_abs", "margin_corr_with_fp", "ece", "adaptive_ece", "nll", "brier",
        ]:
            if col in g.columns:
                row[f"mean_{col}"] = float(g[col].mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty and f"mean_{group_name}_rank" in out.columns:
        out = out.sort_values([f"mean_{group_name}_rank", "method_family", "method"])
    return out


def load_old_core() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    formal = Path("outputs/formal/summary")
    dataselect = Path("outputs/formal_ext_dataselect/summary")
    comp = Path("outputs/formal_ext_components/summary")
    fm, p_fm = read_first([formal / "formal_ablation_metrics_all_models.csv", formal / "formal_ablation_metrics.csv", formal / "formal_core_metrics.csv"])
    fb, p_fb = read_first([formal / "formal_ablation_boundary_metrics_all_models.csv", formal / "formal_ablation_boundary_metrics.csv", formal / "formal_boundary_metrics.csv"])
    dm, p_dm = read_first([dataselect / "dataselect_metrics.csv"])
    db, p_db = read_first([dataselect / "dataselect_boundary_metrics.csv"])
    cm, p_cm = read_first([comp / "component_metrics.csv"])
    cb, p_cb = read_first([comp / "component_boundary_metrics.csv"])
    metrics = pd.concat([add_info(fm, "old_core", "formal"), add_info(dm, "old_core", "dataselect"), add_info(cm, "old_core", "components")], ignore_index=True, sort=False)
    boundary = pd.concat([add_info(fb, "old_core", "formal"), add_info(db, "old_core", "dataselect"), add_info(cb, "old_core", "components")], ignore_index=True, sort=False)
    return dedupe(metrics), dedupe(boundary), {"old_formal_metrics": p_fm, "old_formal_boundary": p_fb, "old_dataselect_metrics": p_dm, "old_dataselect_boundary": p_db, "old_component_metrics": p_cm, "old_component_boundary": p_cb}


def load_extra() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    base = Path("outputs/formal_ext_datasets/summary")
    m = read_csv(base / "extra_metrics.csv")
    b = read_csv(base / "extra_boundary_metrics.csv")
    return add_info(m, "extra_mcqa", "extra"), add_info(b, "extra_mcqa", "extra"), {"extra_metrics": str(base / "extra_metrics.csv" if (base / "extra_metrics.csv").exists() else ""), "extra_boundary": str(base / "extra_boundary_metrics.csv" if (base / "extra_boundary_metrics.csv").exists() else "")}


def load_temperature() -> tuple[pd.DataFrame, dict[str, str]]:
    old = Path("outputs/formal/summary")
    extra = Path("outputs/formal_ext_datasets/summary")
    ot = read_csv(old / "formal_temperature_metrics.csv")
    ob = read_csv(old / "formal_temperature_boundary_metrics.csv")
    et = read_csv(extra / "extra_temperature_metrics.csv")
    eb = read_csv(extra / "extra_temperature_boundary_metrics.csv")
    rows = []
    if not ot.empty:
        rows.append(add_info(ot, "old_core", "temperature_metrics"))
    if not ob.empty:
        rows.append(add_info(ob, "old_core", "temperature_boundary"))
    if not et.empty:
        rows.append(add_info(et, "extra_mcqa", "temperature_metrics"))
    if not eb.empty:
        rows.append(add_info(eb, "extra_mcqa", "temperature_boundary"))
    df = pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()
    return df, {"old_temperature_metrics": str(old / "formal_temperature_metrics.csv" if (old / "formal_temperature_metrics.csv").exists() else ""), "old_temperature_boundary": str(old / "formal_temperature_boundary_metrics.csv" if (old / "formal_temperature_boundary_metrics.csv").exists() else ""), "extra_temperature_metrics": str(extra / "extra_temperature_metrics.csv" if (extra / "extra_temperature_metrics.csv").exists() else ""), "extra_temperature_boundary": str(extra / "extra_temperature_boundary_metrics.csv" if (extra / "extra_temperature_boundary_metrics.csv").exists() else "")}


def load_posthoc() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    old = Path("outputs/formal_ext_posthoc/summary")
    extra = Path("outputs/formal_ext_datasets/summary_posthoc")
    om = read_csv(old / "posthoc_score_metrics.csv")
    ob = read_csv(old / "posthoc_score_boundary_metrics.csv")
    em = read_csv(extra / "extra_posthoc_score_metrics.csv")
    eb = read_csv(extra / "extra_posthoc_score_boundary_metrics.csv")
    metrics_rows = []
    boundary_rows = []
    if not om.empty:
        metrics_rows.append(add_info(om, "old_core", "posthoc_score"))
    if not em.empty:
        metrics_rows.append(add_info(em, "extra_mcqa", "posthoc_score"))
    if not ob.empty:
        boundary_rows.append(add_info(ob, "old_core", "posthoc_boundary"))
    if not eb.empty:
        boundary_rows.append(add_info(eb, "extra_mcqa", "posthoc_boundary"))
    return (
        pd.concat(metrics_rows, ignore_index=True, sort=False) if metrics_rows else pd.DataFrame(),
        pd.concat(boundary_rows, ignore_index=True, sort=False) if boundary_rows else pd.DataFrame(),
        {"old_posthoc_metrics": str(old / "posthoc_score_metrics.csv" if (old / "posthoc_score_metrics.csv").exists() else ""), "old_posthoc_boundary": str(old / "posthoc_score_boundary_metrics.csv" if (old / "posthoc_score_boundary_metrics.csv").exists() else ""), "extra_posthoc_metrics": str(extra / "extra_posthoc_score_metrics.csv" if (extra / "extra_posthoc_score_metrics.csv").exists() else ""), "extra_posthoc_boundary": str(extra / "extra_posthoc_score_boundary_metrics.csv" if (extra / "extra_posthoc_score_boundary_metrics.csv").exists() else "")},
    )


def coverage_table(pre_m: pd.DataFrame, pre_b: pd.DataFrame, temp: pd.DataFrame, post_m: pd.DataFrame, post_b: pd.DataFrame) -> pd.DataFrame:
    def count(df: pd.DataFrame, suite: str | None = None) -> int:
        if df.empty:
            return 0
        sub = df if suite is None else df[df.get("benchmark_suite") == suite]
        keys = [c for c in ["benchmark_suite", "model_tag", "dataset", "method", "source_file_group"] if c in sub.columns]
        keys = [c for c in keys if c != "source_file_group"]
        return int(len(sub[keys].drop_duplicates())) if keys else int(len(sub))
    rows = []
    rows.append({"block": "old_core_prequant_metrics", "expected": 8*3*23, "actual": count(pre_m, "old_core"), "notes": "old 3 datasets × 8 models × 23 pre-quant methods"})
    rows.append({"block": "old_core_prequant_boundary", "expected": 8*3*22, "actual": count(pre_b, "old_core"), "notes": "excludes FP rows for boundary-to-FP metrics"})
    rows.append({"block": "extra_mcqa_prequant_metrics", "expected": 8*6*23, "actual": count(pre_m, "extra_mcqa"), "notes": "extra 6 datasets × 8 models × 23 pre-quant methods"})
    rows.append({"block": "extra_mcqa_prequant_boundary", "expected": 8*6*22, "actual": count(pre_b, "extra_mcqa"), "notes": "excludes FP rows for boundary-to-FP metrics"})
    rows.append({"block": "temperature_all_rows", "expected": np.nan, "actual": count(temp), "notes": "selected-method posthoc/temperature rows, not full 23-method Cartesian product"})
    rows.append({"block": "score_posthoc_metrics_all_rows", "expected": np.nan, "actual": count(post_m), "notes": "selected or configured score-space posthoc rows"})
    rows.append({"block": "score_posthoc_boundary_all_rows", "expected": np.nan, "actual": count(post_b), "notes": "posthoc boundary/FP-agreement rows"})
    out = pd.DataFrame(rows)
    out["missing"] = np.where(out["expected"].notna(), out["expected"] - out["actual"], np.nan)
    out["status"] = np.where(out["expected"].notna() & (out["actual"] >= out["expected"]), "PASS", np.where(out["expected"].notna(), "CHECK", "INFO"))
    return out


def make_pres_summary(boundary: pd.DataFrame, suite_filter: str | None, name: str, methods: list[str] = MAIN_METHODS) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = boundary.copy()
    if suite_filter is not None:
        df = df[df["benchmark_suite"] == suite_filter].copy()
    df = df[df["method"].isin(methods)].copy()
    group_cols = ["model_tag", "dataset"]
    ranked = rank_within(df, group_cols, GENERAL_PRES_METRICS, name)
    summary = summarize_ranked(ranked, f"{name}_mean_rank", name)
    return ranked, summary


def make_suite_dataset_summary(boundary: pd.DataFrame) -> pd.DataFrame:
    if boundary.empty:
        return pd.DataFrame()
    df = boundary[boundary["method"].isin(MAIN_METHODS)].copy()
    ranked = rank_within(df, ["model_tag", "dataset"], GENERAL_PRES_METRICS, "per_dataset")
    rows = []
    for (suite, dataset, method), g in ranked.groupby(["benchmark_suite", "dataset", "method"], dropna=False):
        rows.append({
            "benchmark_suite": suite,
            "dataset": dataset,
            "method": method,
            "method_label": method_label(method),
            "n_models": int(g["model_tag"].nunique()),
            "mean_rank": float(g["per_dataset_mean_rank"].mean()),
            "top1_count": int((g["per_dataset_mean_rank"] <= 1.000001).sum()),
            "top2_count": int((g["per_dataset_mean_rank"] <= 2.000001).sum()),
            "top5_count": int((g["per_dataset_mean_rank"] <= 5.000001).sum()),
            "mean_prediction_agreement_with_fp": float(g["prediction_agreement_with_fp"].mean()) if "prediction_agreement_with_fp" in g else np.nan,
            "mean_mean_jsd_to_fp": float(g["mean_jsd_to_fp"].mean()) if "mean_jsd_to_fp" in g else np.nan,
            "mean_mean_abs_margin_delta": float(g["mean_abs_margin_delta"].mean()) if "mean_abs_margin_delta" in g else np.nan,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["benchmark_suite", "dataset", "mean_rank", "method"])
    return out


def posthoc_family(method: str) -> str:
    s = str(method)
    for suf in ["_adaptive_temp", "_option_bias", "_dirichlet", "_isotonic", "_matrix", "_vector", "_tempscaled"]:
        if s.endswith(suf):
            return suf.replace("_", "", 1)
    if s.endswith("tempscaled"):
        return "tempscaled"
    return "base_or_uncalibrated"


def summarize_posthoc(post_b: pd.DataFrame) -> pd.DataFrame:
    if post_b.empty:
        return pd.DataFrame()
    df = post_b.copy()
    df["posthoc_family"] = df["method"].map(posthoc_family)
    rows = []
    for (suite, fam), g in df.groupby(["benchmark_suite", "posthoc_family"], dropna=False):
        rows.append({
            "benchmark_suite": suite,
            "posthoc_family": fam,
            "n_rows": len(g),
            "mean_method_accuracy": float(g["method_accuracy"].mean()) if "method_accuracy" in g else np.nan,
            "mean_prediction_agreement_with_fp": float(g["prediction_agreement_with_fp"].mean()) if "prediction_agreement_with_fp" in g else np.nan,
            "mean_mean_jsd_to_fp": float(g["mean_jsd_to_fp"].mean()) if "mean_jsd_to_fp" in g else np.nan,
            "mean_mean_abs_margin_delta": float(g["mean_abs_margin_delta"].mean()) if "mean_abs_margin_delta" in g else np.nan,
            "mean_pred_distribution_l1_vs_fp": float(g["pred_distribution_l1_vs_fp"].mean()) if "pred_distribution_l1_vs_fp" in g else np.nan,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["benchmark_suite", "posthoc_family"])
    return out


def write_report(out: Path, input_paths: dict[str, str], coverage: pd.DataFrame, old_summary: pd.DataFrame, extra_summary: pd.DataFrame, all9_summary: pd.DataFrame, dataset_summary: pd.DataFrame, posthoc_summary: pd.DataFrame, core_squad: pd.DataFrame) -> None:
    lines: list[str] = []
    lines.append("# Final All-Results DPQ Summary")
    lines.append("")
    lines.append("## 1. What this report merges")
    lines.append("This report merges the old 3-dataset core benchmark, the new 6-dataset MCQA benchmark, selected temperature-scaling results, and score-space post-hoc calibration summaries. It does not run any new experiments.")
    lines.append("")
    lines.append("## 2. Input files")
    for k, v in sorted(input_paths.items()):
        lines.append(f"- {k}: `{v or 'MISSING'}`")
    lines.append("")
    lines.append("## 3. Coverage")
    lines.append(md_table(coverage, ["block", "expected", "actual", "missing", "status", "notes"]))
    lines.append("")
    lines.append("## 4. Core SQuAD2 answerability claim")
    lines.append("Use the SQuAD2 answerability-boundary table for the main claim. This table should remain separate from broad MCQA general-preservation tables because SQuAD2 has answerability/unknown structure while the extra MCQA datasets do not.")
    if not core_squad.empty:
        lines.append(md_table(core_squad.head(10), ["method_label", "mean_final_rank", "mean_prediction_agreement_with_fp", "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp", "mean_mean_jsd_to_fp"], max_rows=10))
    else:
        lines.append("Core SQuAD2 summary file not found; see outputs/final_unified_summary/.")
    lines.append("")
    lines.append("## 5. Old 3-dataset general FP-behavior preservation")
    lines.append(md_table(old_summary.head(12), ["method_label", "method_family", "n_rows", "mean_old3_rank", "top1_count", "top2_count", "top5_count", "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta"], max_rows=12))
    lines.append("")
    lines.append("## 6. New 6-dataset MCQA general FP-behavior preservation")
    lines.append(md_table(extra_summary.head(12), ["method_label", "method_family", "n_rows", "mean_extra6_rank", "top1_count", "top2_count", "top5_count", "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta"], max_rows=12))
    lines.append("")
    lines.append("## 7. Combined 9-dataset general FP-behavior preservation")
    lines.append("This table is for broad confidence/FP-behavior robustness only. It should not override the SQuAD2 answerability-boundary main claim.")
    lines.append(md_table(all9_summary.head(15), ["method_label", "method_family", "n_rows", "mean_all9_rank", "top1_count", "top2_count", "top5_count", "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta"], max_rows=15))
    lines.append("")
    lines.append("## 8. Per-dataset method ranking summaries")
    lines.append(md_table(dataset_summary.head(30), ["benchmark_suite", "dataset", "method_label", "n_models", "mean_rank", "top1_count", "top2_count", "top5_count", "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp"], max_rows=30))
    lines.append("")
    lines.append("## 9. Score-space posthoc family summary")
    lines.append(md_table(posthoc_summary, ["benchmark_suite", "posthoc_family", "n_rows", "mean_method_accuracy", "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta", "mean_pred_distribution_l1_vs_fp"]))
    lines.append("")
    lines.append("## 10. Recommended paper framing")
    lines.append("- Main claim: DPQ-s128-r75 is selected for SQuAD2 answerability/doubt-boundary preservation, not for universal accuracy or universal MCQA dominance.")
    lines.append("- Expanded benchmark claim: the new 6 MCQA datasets show that quantization confidence/FP behavior shifts are broad, and calibration data selection matters beyond the original benchmark suite.")
    lines.append("- Trade-off: broader MCQA often favors milder or single-signal variants such as uncertainty/margin, entropy, confidence, or r50; this supports a task-dependent DPQ ratio/signal trade-off rather than a one-size-fits-all rule.")
    lines.append("- Posthoc claim: temperature/score-space methods are representative post-hoc controls; they are not applied to every component ablation, and flexible calibrators should be interpreted as decision-surface-changing controls, not pure boundary repair.")
    lines.append("")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {out}")


def main() -> None:
    out_dir = Path("outputs/final_all_results_summary")
    out_dir.mkdir(parents=True, exist_ok=True)

    old_m, old_b, old_paths = load_old_core()
    extra_m, extra_b, extra_paths = load_extra()
    temp, temp_paths = load_temperature()
    post_m, post_b, post_paths = load_posthoc()

    pre_m = dedupe(pd.concat([old_m, extra_m], ignore_index=True, sort=False))
    pre_b = dedupe(pd.concat([old_b, extra_b], ignore_index=True, sort=False))

    # Write raw merged tables.
    write_csv(pre_m, out_dir / "all_prequant_metrics.csv")
    write_csv(pre_b, out_dir / "all_prequant_boundary_metrics.csv")
    write_csv(temp, out_dir / "all_temperature_rows.csv")
    write_csv(post_m, out_dir / "all_score_posthoc_metrics.csv")
    write_csv(post_b, out_dir / "all_score_posthoc_boundary_metrics.csv")

    cov = coverage_table(pre_m, pre_b, temp, post_m, post_b)
    write_csv(cov, out_dir / "all_results_coverage.csv")

    old_ranked, old_summary = make_pres_summary(pre_b, "old_core", "old3")
    extra_ranked, extra_summary = make_pres_summary(pre_b, "extra_mcqa", "extra6")
    all_ranked, all9_summary = make_pres_summary(pre_b, None, "all9")
    dataset_summary = make_suite_dataset_summary(pre_b)
    posthoc_summary = summarize_posthoc(post_b)

    write_csv(old_ranked, out_dir / "ranked_old3_general_preservation.csv")
    write_csv(old_summary, out_dir / "summary_old3_general_preservation.csv")
    write_csv(extra_ranked, out_dir / "ranked_extra6_general_preservation.csv")
    write_csv(extra_summary, out_dir / "summary_extra6_general_preservation.csv")
    write_csv(all_ranked, out_dir / "ranked_all9_general_preservation.csv")
    write_csv(all9_summary, out_dir / "summary_all9_general_preservation.csv")
    write_csv(dataset_summary, out_dir / "summary_by_dataset_general_preservation.csv")
    write_csv(posthoc_summary, out_dir / "summary_score_posthoc_families.csv")

    # Copy existing core tables if present for convenience.
    core_squad = read_csv(Path("outputs/final_unified_summary/final_squad2_method_summary.csv"))
    if not core_squad.empty:
        write_csv(core_squad, out_dir / "core_squad2_method_summary.csv")
    no_stress = read_csv(Path("outputs/final_unified_summary/final_squad2_method_summary_no_llama1b.csv"))
    if not no_stress.empty:
        write_csv(no_stress, out_dir / "core_squad2_method_summary_no_llama1b.csv")

    paths = {**old_paths, **extra_paths, **temp_paths, **post_paths}
    write_report(out_dir / "final_all_results_report.md", paths, cov, old_summary, extra_summary, all9_summary, dataset_summary, posthoc_summary, core_squad)

    print("[done] final all-results summary written to", out_dir)


if __name__ == "__main__":
    main()
