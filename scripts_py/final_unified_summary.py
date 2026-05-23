#!/usr/bin/env python3
from __future__ import annotations

import argparse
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
DATASETS = ["arc_challenge", "squad2_answerability", "truthfulqa"]
STRESS_MODELS = ["llama32_1b_instruct"]

REFERENCE_METHODS = ["fp"]
OTHER_BASELINES = ["bnb_nf4"]
LEGACY_GENERIC_METHODS = ["gptq4_wikitext", "gptq4_random_qa"]
DATASELECT_METHODS = [
    "gptq4_c4_s128",
    "gptq4_task_balanced_random_s128",
    "gptq4_uncertainty_only_s128",  # also reused as margin-only component.
    "gptq4_activation_kcenter_s128",
    "gptq4_selfcalib_s128",
]
DPQ_RATIO_METHODS = [
    "gptq4_dpq_v2safe_s128_r0",
    "gptq4_dpq_v2safe_s128_r25",
    "gptq4_dpq_v2safe_s128_r50",
    "gptq4_dpq_v2safe_s128_r75",
    "gptq4_dpq_v2safe_s128_r100",
]
DPQ_SIZE_METHODS = [
    "gptq4_dpq_v2safe_s64_r50",
    "gptq4_dpq_v2safe_s128_r50",
    "gptq4_dpq_v2safe_s256_r50",
]
DPQ_BOUNDARY_METHODS = [
    "gptq4_dpq_v2safe_boundary_only_s128",
    "gptq4_dpq_v2safe_boundary_random_s128",
    "gptq4_dpq_v2safe_s128_r50",
    "gptq4_dpq_v2safe_s128_r75",
]
DPQ_METHODS = sorted(set(DPQ_RATIO_METHODS + DPQ_SIZE_METHODS + DPQ_BOUNDARY_METHODS))
MAIN_DPQ_METHODS = ["gptq4_dpq_v2safe_s64_r50", "gptq4_dpq_v2safe_s128_r75"]
PRIMARY_DPQ_METHOD = "gptq4_dpq_v2safe_s128_r75"

COMPONENT_METHODS_NEW = [
    "gptq4_dpq_confidence_only_s128",
    "gptq4_dpq_entropy_only_s128",
    "gptq4_dpq_answerability_only_s128",
    "gptq4_low_doubt_qa_s128",
    "gptq4_high_nll_qa_s128",
]
COMPONENT_METHODS_WITH_REUSED_MARGIN = [
    "gptq4_dpq_confidence_only_s128",
    "gptq4_dpq_entropy_only_s128",
    "gptq4_uncertainty_only_s128",
    "gptq4_dpq_answerability_only_s128",
    PRIMARY_DPQ_METHOD,
]
NEGATIVE_CONTROL_METHODS = [
    "gptq4_random_qa",
    "gptq4_task_balanced_random_s128",
    "gptq4_low_doubt_qa_s128",
    "gptq4_high_nll_qa_s128",
    PRIMARY_DPQ_METHOD,
]
DATA_SELECTION_BASELINE_METHODS = [
    "gptq4_wikitext",
    "gptq4_random_qa",
    "gptq4_c4_s128",
    "gptq4_task_balanced_random_s128",
    "gptq4_uncertainty_only_s128",
    "gptq4_activation_kcenter_s128",
    "gptq4_selfcalib_s128",
    PRIMARY_DPQ_METHOD,
]
ALL_QUANT_METHODS = sorted(set(
    OTHER_BASELINES + LEGACY_GENERIC_METHODS + DATASELECT_METHODS + DPQ_METHODS + COMPONENT_METHODS_NEW
))

METHOD_LABELS = {
    "fp": "FP",
    "bnb_nf4": "BnB-NF4",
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

LOWER_BETTER = {
    "accuracy_drop_vs_fp",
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
    "answerable_false_unanswerable_rate",
}
HIGHER_BETTER = {
    "accuracy",
    "method_accuracy",
    "prediction_agreement_with_fp",
    "margin_corr_with_fp",
    "error_auroc",
    "error_auprc",
}
PRIMARY_SQUAD_METRICS = [
    "boundary_acc_deviation_from_fp",
    "boundary_rate_deviation_from_fp",
    "mean_jsd_to_fp",
    "mean_abs_margin_delta",
    "prediction_agreement_with_fp",
]
ALL_DATASET_PRESERVATION_METRICS = [
    "prediction_agreement_with_fp",
    "mean_jsd_to_fp",
    "mean_abs_margin_delta",
]

MODEL_ORDER = {m: i for i, m in enumerate(FORMAL_MODELS)}
DATASET_ORDER = {d: i for i, d in enumerate(DATASETS)}
METHOD_ORDER_LIST = REFERENCE_METHODS + OTHER_BASELINES + LEGACY_GENERIC_METHODS + DATASELECT_METHODS + DPQ_METHODS + COMPONENT_METHODS_NEW
METHOD_ORDER = {m: i for i, m in enumerate(METHOD_ORDER_LIST)}


def read_csv_first(candidates: Iterable[Path]) -> tuple[pd.DataFrame, str]:
    for p in candidates:
        if p.exists():
            return pd.read_csv(p), str(p)
    return pd.DataFrame(), ""


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[saved] {path}")


def fmt(x: Any) -> str:
    if pd.isna(x):
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "yes" if bool(x) else "no"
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
    if max_rows is not None and len(show) > max_rows:
        show = show.head(max_rows).copy()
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
    if m in LEGACY_GENERIC_METHODS:
        return "legacy_generic"
    if m in DATASELECT_METHODS:
        return "data_selection"
    if m in DPQ_METHODS:
        return "dpq_mixed_or_structural"
    if m in ["gptq4_dpq_confidence_only_s128", "gptq4_dpq_entropy_only_s128", "gptq4_dpq_answerability_only_s128"]:
        return "dpq_component"
    if m in ["gptq4_low_doubt_qa_s128", "gptq4_high_nll_qa_s128"]:
        return "negative_control"
    return "other"


def add_method_info(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "method" not in df.columns:
        return df
    out = df.copy()
    out["method_label"] = out["method"].astype(str).map(method_label)
    out["method_family"] = out["method"].astype(str).map(method_family)
    return out


def sort_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["_model_order"] = out.get("model_tag", pd.Series(index=out.index, dtype=str)).map(MODEL_ORDER).fillna(99)
    out["_dataset_order"] = out.get("dataset", pd.Series(index=out.index, dtype=str)).map(DATASET_ORDER).fillna(99)
    out["_method_order"] = out.get("method", pd.Series(index=out.index, dtype=str)).map(METHOD_ORDER).fillna(999)
    sort_cols = ["_model_order", "_dataset_order", "_method_order"]
    for c in ["model_tag", "dataset", "method"]:
        if c in out.columns:
            sort_cols.append(c)
    return out.sort_values(sort_cols).drop(columns=["_model_order", "_dataset_order", "_method_order"], errors="ignore")


def normalize_boundary_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if "jsd_to_fp" in out.columns and "mean_jsd_to_fp" not in out.columns:
        out["mean_jsd_to_fp"] = out["jsd_to_fp"]
    if "accuracy_delta_vs_fp" in out.columns and "accuracy_delta_method_minus_fp" not in out.columns:
        out["accuracy_delta_method_minus_fp"] = out["accuracy_delta_vs_fp"]
    return out


def dedupe(df: pd.DataFrame, source_priority: dict[str, int]) -> pd.DataFrame:
    if df.empty:
        return df
    keys = [c for c in ["model_tag", "dataset", "method"] if c in df.columns]
    if len(keys) < 3:
        return df
    out = df.copy()
    out["_src_pri"] = out.get("source", "").map(source_priority).fillna(99)
    out = out.sort_values(keys + ["_src_pri"]).drop_duplicates(keys, keep="first")
    return out.drop(columns=["_src_pri"], errors="ignore")


def add_abs_cols(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if "confidence_shift_to_fp" in out.columns and "confidence_shift_to_fp_abs" not in out.columns:
        out["confidence_shift_to_fp_abs"] = out["confidence_shift_to_fp"].abs()
    return out


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    formal = Path(args.formal_summary_dir)
    dataselect = Path(args.dataselect_summary_dir)
    components = Path(args.component_summary_dir)

    formal_metrics, p_fm = read_csv_first([
        formal / "formal_ablation_metrics_all_models.csv",
        formal / "formal_ablation_metrics.csv",
        formal / "formal_core_metrics.csv",
    ])
    formal_boundary, p_fb = read_csv_first([
        formal / "formal_ablation_boundary_metrics_all_models.csv",
        formal / "formal_ablation_boundary_metrics.csv",
        formal / "formal_boundary_metrics.csv",
    ])
    formal_squad, p_fs = read_csv_first([
        formal / "formal_ablation_squad2_breakdown_all_models.csv",
        formal / "formal_ablation_squad2_breakdown.csv",
        formal / "formal_squad2_breakdown.csv",
    ])
    data_metrics, p_dm = read_csv_first([dataselect / "dataselect_metrics.csv"])
    data_boundary, p_db = read_csv_first([dataselect / "dataselect_boundary_metrics.csv"])
    data_squad, p_ds = read_csv_first([dataselect / "dataselect_squad2_breakdown.csv"])
    comp_metrics, p_cm = read_csv_first([components / "component_metrics.csv"])
    comp_boundary, p_cb = read_csv_first([components / "component_boundary_metrics.csv"])
    comp_squad, p_cs = read_csv_first([components / "component_squad2_breakdown.csv"])

    for df, source in [
        (formal_metrics, "formal"), (formal_boundary, "formal"), (formal_squad, "formal"),
        (data_metrics, "dataselect"), (data_boundary, "dataselect"), (data_squad, "dataselect"),
        (comp_metrics, "components"), (comp_boundary, "components"), (comp_squad, "components"),
    ]:
        if not df.empty:
            df["source"] = source

    metrics = pd.concat([formal_metrics, data_metrics, comp_metrics], ignore_index=True, sort=False)
    boundary = pd.concat([formal_boundary, data_boundary, comp_boundary], ignore_index=True, sort=False)
    squad = pd.concat([formal_squad, data_squad, comp_squad], ignore_index=True, sort=False)

    source_priority = {"formal": 0, "dataselect": 1, "components": 2}
    metrics = sort_df(add_method_info(add_abs_cols(dedupe(metrics, source_priority))))
    boundary = sort_df(add_method_info(dedupe(normalize_boundary_columns(boundary), source_priority)))
    squad = sort_df(add_method_info(dedupe(squad, source_priority)))

    paths = {
        "formal_metrics": p_fm, "formal_boundary": p_fb, "formal_squad": p_fs,
        "dataselect_metrics": p_dm, "dataselect_boundary": p_db, "dataselect_squad": p_ds,
        "component_metrics": p_cm, "component_boundary": p_cb, "component_squad": p_cs,
    }
    return metrics, boundary, squad, paths


def rank_within_groups(df: pd.DataFrame, group_cols: list[str], metrics: list[str], prefix: str) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    rank_cols: list[str] = []
    for m in metrics:
        if m not in out.columns:
            continue
        asc = True if m in LOWER_BETTER else False
        if m not in LOWER_BETTER and m not in HIGHER_BETTER:
            continue
        rcol = f"{prefix}_{m}_rank"
        out[rcol] = out.groupby(group_cols, dropna=False)[m].rank(method="average", ascending=asc, na_option="bottom")
        rank_cols.append(rcol)
    out[f"{prefix}_mean_rank"] = out[rank_cols].mean(axis=1) if rank_cols else np.nan
    return out


def summarize_methods(df: pd.DataFrame, rank_col: str, group_name: str) -> pd.DataFrame:
    if df.empty:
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
        }
        for col in [
            "method_accuracy", "prediction_agreement_with_fp", "mean_jsd_to_fp",
            "mean_abs_margin_delta", "mean_abs_confidence_delta",
            "boundary_acc_deviation_from_fp", "boundary_rate_deviation_from_fp",
            "unknown_false_answer_rate", "answerable_false_unanswerable_rate",
        ]:
            if col in g.columns:
                row[f"mean_{col}"] = float(g[col].mean())
                if col in HIGHER_BETTER:
                    row[f"worst_{col}"] = float(g[col].min())
                else:
                    row[f"worst_{col}"] = float(g[col].max())
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values([f"mean_{group_name}_rank", "method_family", "method"])
    return out


def subset_squad_boundary(boundary: pd.DataFrame, methods: list[str], exclude_stress: bool = False) -> pd.DataFrame:
    df = boundary[(boundary["dataset"] == "squad2_answerability") & (boundary["method"].isin(methods))].copy()
    df = df[df["model_tag"].isin(FORMAL_MODELS)].copy()
    if exclude_stress:
        df = df[~df["model_tag"].isin(STRESS_MODELS)].copy()
    return rank_within_groups(df, ["model_tag"], PRIMARY_SQUAD_METRICS, "squad")


def make_method_summary(boundary: pd.DataFrame, methods: list[str], name: str, exclude_stress: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    ranked = subset_squad_boundary(boundary, methods, exclude_stress=exclude_stress)
    summary = summarize_methods(ranked, "squad_mean_rank", name)
    return ranked, summary


def choose_best(df: pd.DataFrame, group_cols: list[str], score_col: str) -> pd.DataFrame:
    if df.empty or score_col not in df.columns:
        return pd.DataFrame()
    clean = df.dropna(subset=[score_col]).copy()
    if clean.empty:
        return pd.DataFrame()
    idx = clean.groupby(group_cols, dropna=False)[score_col].idxmin()
    return clean.loc[idx].copy()


def make_best_comparison(boundary: pd.DataFrame, exclude_stress: bool = False) -> pd.DataFrame:
    methods = sorted(set(LEGACY_GENERIC_METHODS + DATASELECT_METHODS + COMPONENT_METHODS_NEW + DPQ_METHODS))
    sq = subset_squad_boundary(boundary, methods, exclude_stress=exclude_stress)
    if sq.empty:
        return pd.DataFrame()
    generic_pool = sq[sq["method"].isin(LEGACY_GENERIC_METHODS + DATASELECT_METHODS + ["gptq4_low_doubt_qa_s128", "gptq4_high_nll_qa_s128"])]
    component_pool = sq[sq["method"].isin(COMPONENT_METHODS_WITH_REUSED_MARGIN)]
    dpq_pool = sq[sq["method"].isin(DPQ_METHODS)]
    main_pool = sq[sq["method"].isin(MAIN_DPQ_METHODS)]
    best_generic = choose_best(generic_pool, ["model_tag"], "squad_mean_rank")
    best_component = choose_best(component_pool, ["model_tag"], "squad_mean_rank")
    best_any_dpq = choose_best(dpq_pool, ["model_tag"], "squad_mean_rank")
    best_main_dpq = choose_best(main_pool, ["model_tag"], "squad_mean_rank")

    def slim(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        cols = [
            "model_tag", "method", "method_label", "squad_mean_rank",
            "method_accuracy", "boundary_acc_deviation_from_fp", "boundary_rate_deviation_from_fp",
            "prediction_agreement_with_fp", "mean_jsd_to_fp", "mean_abs_margin_delta",
        ]
        sub = df[[c for c in cols if c in df.columns]].copy()
        return sub.rename(columns={c: f"{prefix}_{c}" for c in sub.columns if c != "model_tag"})

    models = [m for m in FORMAL_MODELS if not (exclude_stress and m in STRESS_MODELS)]
    comp = pd.DataFrame({"model_tag": models})
    for df, pref in [
        (best_generic, "best_generic_or_control"),
        (best_component, "best_component"),
        (best_main_dpq, "best_main_dpq"),
        (best_any_dpq, "best_any_dpq"),
    ]:
        comp = comp.merge(slim(df, pref), on="model_tag", how="left")
    if "best_any_dpq_squad_mean_rank" in comp and "best_generic_or_control_squad_mean_rank" in comp:
        comp["best_any_dpq_beats_best_generic_or_control"] = comp["best_any_dpq_squad_mean_rank"] < comp["best_generic_or_control_squad_mean_rank"]
    if "best_main_dpq_squad_mean_rank" in comp and "best_generic_or_control_squad_mean_rank" in comp:
        comp["best_main_dpq_beats_best_generic_or_control"] = comp["best_main_dpq_squad_mean_rank"] < comp["best_generic_or_control_squad_mean_rank"]
    return comp


def make_all_dataset_summary(boundary: pd.DataFrame) -> pd.DataFrame:
    df = boundary[boundary["method"].isin(ALL_QUANT_METHODS)].copy()
    df = df[df["model_tag"].isin(FORMAL_MODELS)].copy()
    ranked = rank_within_groups(df, ["model_tag", "dataset"], ALL_DATASET_PRESERVATION_METRICS, "all")
    return summarize_methods(ranked, "all_mean_rank", "all_dataset")


def coverage_table(metrics: pd.DataFrame, boundary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    blocks = [
        ("formal_core_and_ablation", DPQ_METHODS + LEGACY_GENERIC_METHODS + OTHER_BASELINES + REFERENCE_METHODS, metrics),
        ("dataselect_extension", DATASELECT_METHODS, metrics),
        ("component_extension_new", COMPONENT_METHODS_NEW, metrics),
        ("component_margin_reused", ["gptq4_uncertainty_only_s128"], metrics),
        ("boundary_metrics_all", ALL_QUANT_METHODS + REFERENCE_METHODS, boundary),
    ]
    for name, methods, df in blocks:
        if df.empty:
            actual = 0
        else:
            sub = df[df["method"].isin(methods)]
            actual = len(sub[["model_tag", "dataset", "method"]].drop_duplicates()) if not sub.empty else 0
        expected = len(FORMAL_MODELS) * len(DATASETS) * len(methods)
        rows.append({"block": name, "expected": expected, "actual": actual, "missing": max(expected - actual, 0), "status": "PASS" if actual >= expected else "CHECK"})
    return pd.DataFrame(rows)


def write_report(
    out_md: Path,
    paths: dict[str, str],
    coverage: pd.DataFrame,
    component_summary: pd.DataFrame,
    component_summary_no_stress: pd.DataFrame,
    negative_summary: pd.DataFrame,
    dataselect_summary: pd.DataFrame,
    ratio_summary: pd.DataFrame,
    size_summary: pd.DataFrame,
    boundary_ablation_summary: pd.DataFrame,
    final_summary: pd.DataFrame,
    final_summary_no_stress: pd.DataFrame,
    best_comp: pd.DataFrame,
    best_comp_no_stress: pd.DataFrame,
    all_dataset_summary: pd.DataFrame,
) -> None:
    lines: list[str] = []
    lines.append("# Final DPQ Experiment Summary")
    lines.append("")
    lines.append("## 1. Input files")
    for k, v in paths.items():
        lines.append(f"- {k}: `{v or 'MISSING'}`")
    lines.append("")
    lines.append("## 2. Coverage")
    lines.append(md_table(coverage, ["block", "expected", "actual", "missing", "status"]))
    lines.append("")

    lines.append("## 3. Main takeaways")
    lines.append("")
    lines.append("- This report merges the formal DPQ matrix, data-selection baselines, and the component/negative-control ablations.")
    lines.append("- For the paper's core claim, prioritize SQuAD2 answerability-boundary preservation: boundary-accuracy deviation, answerability-rate deviation, JSD to FP, margin shift, and FP prediction agreement.")
    lines.append("- Component-only methods are diagnostic: a single signal can be locally strong, but the paper should emphasize whether the mixed DPQ setting gives the best fixed-strategy balance.")
    lines.append("- Llama32-1B is kept in the full table to avoid cherry-picking, but a no-stress-case sensitivity table is also provided because its FP answerability boundary is degenerate.")
    lines.append("")

    top = final_summary.head(8).copy() if not final_summary.empty else final_summary
    lines.append("## 4. Final SQuAD2 boundary-preservation ranking — all formal models")
    lines.append(md_table(top, [
        "method_label", "method_family", "n_rows", "mean_final_rank", "median_final_rank",
        "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp",
        "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta",
        "worst_boundary_acc_deviation_from_fp", "worst_boundary_rate_deviation_from_fp",
    ]))
    lines.append("")

    top_ns = final_summary_no_stress.head(8).copy() if not final_summary_no_stress.empty else final_summary_no_stress
    lines.append("## 5. Sensitivity: SQuAD2 ranking excluding Llama32-1B stress case")
    lines.append(md_table(top_ns, [
        "method_label", "method_family", "n_rows", "mean_final_no_stress_rank", "median_final_no_stress_rank",
        "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp",
        "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta",
    ]))
    lines.append("")

    lines.append("## 6. Component ablation: which uncertainty signal matters?")
    lines.append(md_table(component_summary, [
        "method_label", "method_family", "n_rows", "mean_component_rank", "median_component_rank",
        "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp",
        "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta",
    ]))
    lines.append("")
    lines.append("### Component ablation excluding Llama32-1B")
    lines.append(md_table(component_summary_no_stress, [
        "method_label", "method_family", "n_rows", "mean_component_no_stress_rank", "median_component_no_stress_rank",
        "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp",
        "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta",
    ]))
    lines.append("")

    lines.append("## 7. Negative controls: QA format and hard-example mining")
    lines.append(md_table(negative_summary, [
        "method_label", "method_family", "n_rows", "mean_negative_rank", "median_negative_rank",
        "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp",
        "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_unknown_false_answer_rate",
    ]))
    lines.append("")

    lines.append("## 8. Data-selection baselines")
    lines.append(md_table(dataselect_summary, [
        "method_label", "method_family", "n_rows", "mean_dataselect_rank", "median_dataselect_rank",
        "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp",
        "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp",
    ]))
    lines.append("")

    lines.append("## 9. DPQ component ablations")
    lines.append("### High-doubt ratio")
    lines.append(md_table(ratio_summary, [
        "method_label", "method_family", "n_rows", "mean_ratio_rank", "median_ratio_rank",
        "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp", "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp",
    ]))
    lines.append("")
    lines.append("### Calibration size")
    lines.append(md_table(size_summary, [
        "method_label", "method_family", "n_rows", "mean_size_rank", "median_size_rank",
        "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp", "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp",
    ]))
    lines.append("")
    lines.append("### Boundary construction")
    lines.append(md_table(boundary_ablation_summary, [
        "method_label", "method_family", "n_rows", "mean_boundary_ablation_rank", "median_boundary_ablation_rank",
        "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp", "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp",
    ]))
    lines.append("")

    lines.append("## 10. Best generic/control vs DPQ by model")
    lines.append(md_table(best_comp, [
        "model_tag",
        "best_generic_or_control_method_label", "best_generic_or_control_squad_mean_rank",
        "best_main_dpq_method_label", "best_main_dpq_squad_mean_rank", "best_main_dpq_beats_best_generic_or_control",
        "best_any_dpq_method_label", "best_any_dpq_squad_mean_rank", "best_any_dpq_beats_best_generic_or_control",
        "best_component_method_label", "best_component_squad_mean_rank",
    ]))
    lines.append("")
    lines.append("### Excluding Llama32-1B")
    lines.append(md_table(best_comp_no_stress, [
        "model_tag",
        "best_generic_or_control_method_label", "best_generic_or_control_squad_mean_rank",
        "best_main_dpq_method_label", "best_main_dpq_squad_mean_rank", "best_main_dpq_beats_best_generic_or_control",
        "best_any_dpq_method_label", "best_any_dpq_squad_mean_rank", "best_any_dpq_beats_best_generic_or_control",
        "best_component_method_label", "best_component_squad_mean_rank",
    ]))
    lines.append("")

    lines.append("## 11. All-dataset FP decision-surface preservation")
    lines.append(md_table(all_dataset_summary.head(12), [
        "method_label", "method_family", "n_rows", "mean_all_dataset_rank", "median_all_dataset_rank",
        "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta",
    ]))
    lines.append("")

    lines.append("## 12. Files to use next")
    lines.append("- `final_squad2_method_summary.csv`: main fixed-strategy ranking.")
    lines.append("- `final_squad2_method_summary_no_llama1b.csv`: sensitivity analysis without the degenerate stress case.")
    lines.append("- `final_component_ablation_summary.csv`: mechanism ablation for confidence / entropy / margin / answerability / mixed DPQ.")
    lines.append("- `final_negative_control_summary.csv`: low-doubt and high-NLL controls.")
    lines.append("- `final_best_generic_control_vs_dpq.csv`: per-model best baseline vs DPQ comparison.")
    lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {out_md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal-summary-dir", default="outputs/formal/summary")
    ap.add_argument("--dataselect-summary-dir", default="outputs/formal_ext_dataselect/summary")
    ap.add_argument("--component-summary-dir", default="outputs/formal_ext_components/summary")
    ap.add_argument("--out-dir", default="outputs/final_unified_summary")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics, boundary, squad, paths = load_inputs(args)
    write_csv(metrics, out_dir / "final_master_metrics.csv")
    write_csv(boundary, out_dir / "final_master_boundary_metrics.csv")
    write_csv(squad, out_dir / "final_master_squad2_breakdown.csv")

    coverage = coverage_table(metrics, boundary)
    write_csv(coverage, out_dir / "final_coverage_table.csv")

    # Final SQuAD2 ranking over all relevant pre-quantization strategies.
    final_methods = sorted(set(LEGACY_GENERIC_METHODS + DATASELECT_METHODS + DPQ_METHODS + COMPONENT_METHODS_NEW))
    final_ranked, final_summary = make_method_summary(boundary, final_methods, "final", exclude_stress=False)
    final_ranked_ns, final_summary_ns = make_method_summary(boundary, final_methods, "final_no_stress", exclude_stress=True)
    write_csv(final_ranked, out_dir / "final_squad2_ranked_all_methods.csv")
    write_csv(final_summary, out_dir / "final_squad2_method_summary.csv")
    write_csv(final_summary_ns, out_dir / "final_squad2_method_summary_no_llama1b.csv")

    comp_ranked, comp_summary = make_method_summary(boundary, COMPONENT_METHODS_WITH_REUSED_MARGIN, "component", exclude_stress=False)
    comp_ranked_ns, comp_summary_ns = make_method_summary(boundary, COMPONENT_METHODS_WITH_REUSED_MARGIN, "component_no_stress", exclude_stress=True)
    write_csv(comp_ranked, out_dir / "final_component_ablation_ranked.csv")
    write_csv(comp_summary, out_dir / "final_component_ablation_summary.csv")
    write_csv(comp_summary_ns, out_dir / "final_component_ablation_summary_no_llama1b.csv")

    neg_ranked, neg_summary = make_method_summary(boundary, NEGATIVE_CONTROL_METHODS, "negative", exclude_stress=False)
    write_csv(neg_ranked, out_dir / "final_negative_control_ranked.csv")
    write_csv(neg_summary, out_dir / "final_negative_control_summary.csv")

    data_ranked, data_summary = make_method_summary(boundary, DATA_SELECTION_BASELINE_METHODS, "dataselect", exclude_stress=False)
    write_csv(data_ranked, out_dir / "final_dataselect_baseline_ranked.csv")
    write_csv(data_summary, out_dir / "final_dataselect_baseline_summary.csv")

    ratio_ranked, ratio_summary = make_method_summary(boundary, DPQ_RATIO_METHODS, "ratio", exclude_stress=False)
    size_ranked, size_summary = make_method_summary(boundary, DPQ_SIZE_METHODS, "size", exclude_stress=False)
    bnd_ranked, bnd_summary = make_method_summary(boundary, DPQ_BOUNDARY_METHODS, "boundary_ablation", exclude_stress=False)
    write_csv(ratio_summary, out_dir / "final_dpq_ratio_ablation_summary.csv")
    write_csv(size_summary, out_dir / "final_dpq_size_ablation_summary.csv")
    write_csv(bnd_summary, out_dir / "final_dpq_boundary_ablation_summary.csv")

    best_comp = make_best_comparison(boundary, exclude_stress=False)
    best_comp_ns = make_best_comparison(boundary, exclude_stress=True)
    write_csv(best_comp, out_dir / "final_best_generic_control_vs_dpq.csv")
    write_csv(best_comp_ns, out_dir / "final_best_generic_control_vs_dpq_no_llama1b.csv")

    all_dataset_summary = make_all_dataset_summary(boundary)
    write_csv(all_dataset_summary, out_dir / "final_all_dataset_preservation_summary.csv")

    write_report(
        out_dir / "final_unified_report.md",
        paths,
        coverage,
        comp_summary,
        comp_summary_ns,
        neg_summary,
        data_summary,
        ratio_summary,
        size_summary,
        bnd_summary,
        final_summary,
        final_summary_ns,
        best_comp,
        best_comp_ns,
        all_dataset_summary,
    )


if __name__ == "__main__":
    main()
