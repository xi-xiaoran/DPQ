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

DPQ_METHODS = [
    "gptq4_dpq_v2safe_s64_r50",
    "gptq4_dpq_v2safe_s128_r0",
    "gptq4_dpq_v2safe_s128_r25",
    "gptq4_dpq_v2safe_s128_r50",
    "gptq4_dpq_v2safe_s128_r75",
    "gptq4_dpq_v2safe_s128_r100",
    "gptq4_dpq_v2safe_s256_r50",
    "gptq4_dpq_v2safe_boundary_only_s128",
    "gptq4_dpq_v2safe_boundary_random_s128",
]
MAIN_DPQ_METHODS = ["gptq4_dpq_v2safe_s64_r50", "gptq4_dpq_v2safe_s128_r75"]
LEGACY_GENERIC_METHODS = ["gptq4_wikitext", "gptq4_random_qa"]
NEW_GENERIC_METHODS = [
    "gptq4_c4_s128",
    "gptq4_task_balanced_random_s128",
    "gptq4_uncertainty_only_s128",
    "gptq4_activation_kcenter_s128",
    "gptq4_selfcalib_s128",
]
GENERIC_METHODS = LEGACY_GENERIC_METHODS + NEW_GENERIC_METHODS
REFERENCE_METHODS = ["fp"]
OTHER_BASELINES = ["bnb_nf4"]

METHOD_LABELS = {
    "fp": "FP",
    "bnb_nf4": "BnB-NF4",
    "gptq4_wikitext": "GPTQ-WikiText",
    "gptq4_random_qa": "GPTQ-RandomQA",
    "gptq4_c4_s128": "GPTQ-C4",
    "gptq4_task_balanced_random_s128": "GPTQ-TaskRandom",
    "gptq4_uncertainty_only_s128": "GPTQ-UncertaintyOnly",
    "gptq4_activation_kcenter_s128": "GPTQ-ActivationKCenter",
    "gptq4_selfcalib_s128": "GPTQ-SelfCalib",
    "gptq4_dpq_v2safe_s64_r50": "DPQ-s64-r50",
    "gptq4_dpq_v2safe_s128_r75": "DPQ-s128-r75",
    "gptq4_dpq_v2safe_s128_r0": "DPQ-s128-r0",
    "gptq4_dpq_v2safe_s128_r25": "DPQ-s128-r25",
    "gptq4_dpq_v2safe_s128_r50": "DPQ-s128-r50",
    "gptq4_dpq_v2safe_s128_r100": "DPQ-s128-r100",
    "gptq4_dpq_v2safe_s256_r50": "DPQ-s256-r50",
    "gptq4_dpq_v2safe_boundary_only_s128": "DPQ-boundary-only",
    "gptq4_dpq_v2safe_boundary_random_s128": "DPQ-boundary-random",
}

LOWER_BETTER = [
    "boundary_acc_deviation_from_fp",
    "boundary_rate_deviation_from_fp",
    "mean_jsd_to_fp",
    "mean_abs_margin_delta",
    "mean_abs_confidence_delta",
    "pred_distribution_l1_vs_fp",
]
HIGHER_BETTER = ["prediction_agreement_with_fp", "margin_corr_with_fp"]
PRIMARY_SQUAD_METRICS = [
    "boundary_acc_deviation_from_fp",
    "boundary_rate_deviation_from_fp",
    "mean_jsd_to_fp",
    "mean_abs_margin_delta",
    "prediction_agreement_with_fp",
]
GENERIC_DATASET_METRICS = [
    "prediction_agreement_with_fp",
    "mean_jsd_to_fp",
    "mean_abs_margin_delta",
]

MODEL_ORDER = {m: i for i, m in enumerate(FORMAL_MODELS)}
DATASET_ORDER = {d: i for i, d in enumerate(DATASETS)}
METHOD_ORDER = {m: i for i, m in enumerate(REFERENCE_METHODS + OTHER_BASELINES + GENERIC_METHODS + DPQ_METHODS)}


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
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            return ""
        return f"{float(x):.4f}"
    return str(x)


def md_table(df: pd.DataFrame, cols: list[str]) -> str:
    cols = [c for c in cols if c in df.columns]
    if df.empty or not cols:
        return "No rows."
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df[cols].iterrows():
        lines.append("| " + " | ".join(fmt(row.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def method_family(method: str) -> str:
    if method in REFERENCE_METHODS:
        return "reference"
    if method in OTHER_BASELINES:
        return "other_baseline"
    if method in DPQ_METHODS or method.startswith("gptq4_dpq"):
        return "dpq"
    if method in NEW_GENERIC_METHODS:
        return "new_generic"
    if method in LEGACY_GENERIC_METHODS:
        return "legacy_generic"
    return "other"


def add_method_info(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "method" not in df.columns:
        return df
    out = df.copy()
    out["method_family"] = out["method"].astype(str).map(method_family)
    out["method_label"] = out["method"].astype(str).map(lambda x: METHOD_LABELS.get(x, x))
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
    # Some older files may use metric names from summarize_stage1.
    ren = {
        "jsd_to_fp": "mean_jsd_to_fp",
        "accuracy_delta_vs_fp": "accuracy_delta_method_minus_fp",
    }
    for a, b in ren.items():
        if a in out.columns and b not in out.columns:
            out[b] = out[a]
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


def add_rank_scores(df: pd.DataFrame, group_cols: list[str], metrics: list[str], prefix: str) -> pd.DataFrame:
    """Add per-group ranks and average rank. Lower average rank is better."""
    if df.empty:
        return df
    out = df.copy()
    rank_cols: list[str] = []
    for m in metrics:
        if m not in out.columns:
            continue
        asc = m in LOWER_BETTER
        if m in HIGHER_BETTER:
            asc = False
        rcol = f"{prefix}_{m}_rank"
        out[rcol] = out.groupby(group_cols, dropna=False)[m].rank(method="average", ascending=asc, na_option="bottom")
        rank_cols.append(rcol)
    if rank_cols:
        out[f"{prefix}_mean_rank"] = out[rank_cols].mean(axis=1)
    else:
        out[f"{prefix}_mean_rank"] = np.nan
    return out


def choose_best_by_group(df: pd.DataFrame, group_cols: list[str], score_col: str) -> pd.DataFrame:
    if df.empty or score_col not in df.columns:
        return pd.DataFrame()
    clean = df.dropna(subset=[score_col]).copy()
    if clean.empty:
        return pd.DataFrame()
    idx = clean.groupby(group_cols, dropna=False)[score_col].idxmin()
    return clean.loc[idx].copy()


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    formal = Path(args.formal_summary_dir)
    dataselect = Path(args.dataselect_summary_dir)
    # Prefer all-model ablation files because they contain the full DPQ Cartesian matrix.
    formal_metrics, formal_metrics_path = read_csv_first([
        formal / "formal_ablation_metrics_all_models.csv",
        formal / "formal_ablation_metrics.csv",
        formal / "formal_core_metrics.csv",
    ])
    formal_boundary, formal_boundary_path = read_csv_first([
        formal / "formal_ablation_boundary_metrics_all_models.csv",
        formal / "formal_ablation_boundary_metrics.csv",
        formal / "formal_boundary_metrics.csv",
    ])
    formal_squad, formal_squad_path = read_csv_first([
        formal / "formal_ablation_squad2_breakdown_all_models.csv",
        formal / "formal_ablation_squad2_breakdown.csv",
        formal / "formal_squad2_breakdown.csv",
    ])

    data_metrics, data_metrics_path = read_csv_first([dataselect / "dataselect_metrics.csv"])
    data_boundary, data_boundary_path = read_csv_first([dataselect / "dataselect_boundary_metrics.csv"])
    data_squad, data_squad_path = read_csv_first([dataselect / "dataselect_squad2_breakdown.csv"])

    if not formal_metrics.empty:
        formal_metrics["source"] = "formal"
    if not formal_boundary.empty:
        formal_boundary["source"] = "formal"
    if not formal_squad.empty:
        formal_squad["source"] = "formal"
    if not data_metrics.empty:
        data_metrics["source"] = "dataselect"
    if not data_boundary.empty:
        data_boundary["source"] = "dataselect"
    if not data_squad.empty:
        data_squad["source"] = "dataselect"

    metrics = pd.concat([formal_metrics, data_metrics], ignore_index=True, sort=False)
    boundary = pd.concat([formal_boundary, data_boundary], ignore_index=True, sort=False)
    squad = pd.concat([formal_squad, data_squad], ignore_index=True, sort=False)

    source_priority = {"formal": 0, "dataselect": 1}
    metrics = dedupe(add_method_info(metrics), source_priority)
    boundary = dedupe(add_method_info(normalize_boundary_columns(boundary)), source_priority)
    squad = dedupe(add_method_info(squad), source_priority)
    metrics = sort_df(metrics)
    boundary = sort_df(boundary)
    squad = sort_df(squad)

    paths = {
        "formal_metrics": formal_metrics_path,
        "formal_boundary": formal_boundary_path,
        "formal_squad": formal_squad_path,
        "dataselect_metrics": data_metrics_path,
        "dataselect_boundary": data_boundary_path,
        "dataselect_squad": data_squad_path,
    }
    return metrics, boundary, squad, paths


def make_squad_comparison(boundary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if boundary.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    sq = boundary[boundary["dataset"] == "squad2_answerability"].copy()
    sq = sq[sq["method"].astype(str) != "fp"].copy()
    sq = sq[sq["model_tag"].isin(FORMAL_MODELS)].copy()
    sq = add_rank_scores(sq, ["model_tag"], PRIMARY_SQUAD_METRICS, "squad")

    dpq = sq[sq["method_family"] == "dpq"].copy()
    main_dpq = sq[sq["method"].isin(MAIN_DPQ_METHODS)].copy()
    generic = sq[sq["method"].isin(GENERIC_METHODS)].copy()

    best_dpq = choose_best_by_group(dpq, ["model_tag"], "squad_mean_rank")
    best_main_dpq = choose_best_by_group(main_dpq, ["model_tag"], "squad_mean_rank")
    best_generic = choose_best_by_group(generic, ["model_tag"], "squad_mean_rank")

    def slim(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        cols = [
            "model_tag", "method", "method_label", "squad_mean_rank",
            "method_accuracy", "prediction_agreement_with_fp", "mean_jsd_to_fp",
            "mean_abs_margin_delta", "fp_pred_A_rate", "method_pred_A_rate",
            "boundary_acc_deviation_from_fp", "boundary_rate_deviation_from_fp",
            "unknown_false_answer_rate", "answerable_false_unanswerable_rate",
        ]
        sub = df[[c for c in cols if c in df.columns]].copy()
        rename = {c: f"{prefix}_{c}" for c in sub.columns if c != "model_tag"}
        return sub.rename(columns=rename)

    comp = pd.DataFrame({"model_tag": FORMAL_MODELS})
    for df, pref in [(best_generic, "best_generic"), (best_main_dpq, "best_main_dpq"), (best_dpq, "best_any_dpq")]:
        s = slim(df, pref)
        comp = comp.merge(s, on="model_tag", how="left")

    if "best_any_dpq_squad_mean_rank" in comp.columns and "best_generic_squad_mean_rank" in comp.columns:
        comp["best_any_dpq_minus_best_generic_rank"] = comp["best_any_dpq_squad_mean_rank"] - comp["best_generic_squad_mean_rank"]
        comp["best_any_dpq_beats_best_generic"] = comp["best_any_dpq_minus_best_generic_rank"] < 0
    if "best_main_dpq_squad_mean_rank" in comp.columns and "best_generic_squad_mean_rank" in comp.columns:
        comp["best_main_dpq_minus_best_generic_rank"] = comp["best_main_dpq_squad_mean_rank"] - comp["best_generic_squad_mean_rank"]
        comp["best_main_dpq_beats_best_generic"] = comp["best_main_dpq_minus_best_generic_rank"] < 0

    # Method-level SQuAD summary.
    keep = sq[sq["method"].isin(GENERIC_METHODS + DPQ_METHODS + OTHER_BASELINES)].copy()
    method_summary = []
    for method, g in keep.groupby("method", sort=False):
        row: dict[str, Any] = {
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "method_family": method_family(method),
            "n_models": int(g["model_tag"].nunique()),
            "mean_squad_rank": float(g["squad_mean_rank"].mean()),
            "median_squad_rank": float(g["squad_mean_rank"].median()),
        }
        for col in [
            "method_accuracy", "prediction_agreement_with_fp", "mean_jsd_to_fp",
            "mean_abs_margin_delta", "boundary_acc_deviation_from_fp",
            "boundary_rate_deviation_from_fp", "unknown_false_answer_rate", "answerable_false_unanswerable_rate",
        ]:
            if col in g.columns:
                row[f"mean_{col}"] = float(g[col].mean())
                row[f"worst_{col}"] = float(g[col].max()) if col not in HIGHER_BETTER else float(g[col].min())
        method_summary.append(row)
    ms = pd.DataFrame(method_summary)
    if not ms.empty:
        ms = ms.sort_values(["mean_squad_rank", "method_family", "method"])

    return sort_df(sq), comp, ms


def make_all_dataset_summary(boundary: pd.DataFrame) -> pd.DataFrame:
    if boundary.empty:
        return pd.DataFrame()
    df = boundary[boundary["method"].isin(GENERIC_METHODS + DPQ_METHODS + OTHER_BASELINES)].copy()
    df = df[df["model_tag"].isin(FORMAL_MODELS)].copy()
    df = add_rank_scores(df, ["model_tag", "dataset"], GENERIC_DATASET_METRICS, "all")
    rows = []
    for method, g in df.groupby("method", sort=False):
        row: dict[str, Any] = {
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "method_family": method_family(method),
            "n_triples": len(g),
            "mean_all_dataset_rank": float(g["all_mean_rank"].mean()),
            "median_all_dataset_rank": float(g["all_mean_rank"].median()),
        }
        for col in ["prediction_agreement_with_fp", "mean_jsd_to_fp", "mean_abs_margin_delta", "method_accuracy"]:
            if col in g.columns:
                row[f"mean_{col}"] = float(g[col].mean())
                row[f"worst_{col}"] = float(g[col].max()) if col != "prediction_agreement_with_fp" else float(g[col].min())
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["mean_all_dataset_rank", "method_family", "method"])
    return out


def build_report(
    out_md: Path,
    paths: dict[str, str],
    metrics: pd.DataFrame,
    boundary: pd.DataFrame,
    squad_ranked: pd.DataFrame,
    squad_comp: pd.DataFrame,
    squad_method_summary: pd.DataFrame,
    all_dataset_summary: pd.DataFrame,
) -> None:
    lines: list[str] = []
    lines.append("# Unified DPQ vs Data-Selection Baselines Report")
    lines.append("")
    lines.append("## 1. Input files")
    lines.append("")
    for k, v in paths.items():
        lines.append(f"- {k}: `{v or 'MISSING'}`")
    lines.append("")
    lines.append("## 2. Coverage snapshot")
    lines.append("")
    if not metrics.empty:
        triples = metrics[["model_tag", "dataset", "method"]].drop_duplicates()
        lines.append(f"- Unified metric triples: **{len(triples)}**")
        lines.append(f"- Models: **{triples['model_tag'].nunique()}**")
        lines.append(f"- Datasets: **{triples['dataset'].nunique()}**")
        lines.append(f"- Methods: **{triples['method'].nunique()}**")
    else:
        lines.append("- No unified metrics loaded.")
    if not boundary.empty:
        btriples = boundary[["model_tag", "dataset", "method"]].drop_duplicates()
        lines.append(f"- Boundary metric triples: **{len(btriples)}**")
    lines.append("")

    lines.append("## 3. Main SQuAD2 uncertainty-boundary comparison")
    lines.append("")
    lines.append("Ranking uses five preservation-oriented metrics per model: lower boundary-accuracy deviation, lower answerability-rate deviation, lower JSD to FP, lower margin delta, and higher prediction agreement with FP. Lower mean rank is better.")
    lines.append("")
    comp_cols = [
        "model_tag",
        "best_generic_method_label", "best_generic_squad_mean_rank", "best_generic_boundary_acc_deviation_from_fp", "best_generic_boundary_rate_deviation_from_fp", "best_generic_prediction_agreement_with_fp", "best_generic_mean_jsd_to_fp",
        "best_main_dpq_method_label", "best_main_dpq_squad_mean_rank", "best_main_dpq_boundary_acc_deviation_from_fp", "best_main_dpq_boundary_rate_deviation_from_fp", "best_main_dpq_prediction_agreement_with_fp", "best_main_dpq_mean_jsd_to_fp", "best_main_dpq_beats_best_generic",
        "best_any_dpq_method_label", "best_any_dpq_squad_mean_rank", "best_any_dpq_boundary_acc_deviation_from_fp", "best_any_dpq_boundary_rate_deviation_from_fp", "best_any_dpq_prediction_agreement_with_fp", "best_any_dpq_mean_jsd_to_fp", "best_any_dpq_beats_best_generic",
    ]
    lines.append(md_table(squad_comp, comp_cols))
    lines.append("")

    if not squad_comp.empty:
        n = len(squad_comp)
        any_wins = int(squad_comp.get("best_any_dpq_beats_best_generic", pd.Series(False, index=squad_comp.index)).fillna(False).sum())
        main_wins = int(squad_comp.get("best_main_dpq_beats_best_generic", pd.Series(False, index=squad_comp.index)).fillna(False).sum())
        lines.append("### Quick verdict")
        lines.append("")
        lines.append(f"- Best-any-DPQ beats the best generic data-selection baseline on **{any_wins}/{n}** SQuAD2 model settings by the preservation rank.")
        lines.append(f"- Best-main-DPQ (`s64_r50` / `s128_r75`) beats the best generic baseline on **{main_wins}/{n}** settings.")
        if any_wins >= max(1, math.ceil(n * 0.5)):
            lines.append("- Automated read: the SQuAD2 boundary evidence is broadly compatible with a 'strong overall DPQ preservation' claim, but inspect failure cases below before claiming SOTA.")
        else:
            lines.append("- Automated read: the current SQuAD2 boundary table does **not** by itself support a simple SOTA claim; either narrow the claim or improve the method.")
        lines.append("")

    lines.append("## 4. Method-level SQuAD2 preservation summary")
    lines.append("")
    ms_cols = [
        "method_label", "method_family", "n_models", "mean_squad_rank", "median_squad_rank",
        "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp", "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta",
        "worst_boundary_acc_deviation_from_fp", "worst_boundary_rate_deviation_from_fp",
    ]
    lines.append(md_table(squad_method_summary, ms_cols))
    lines.append("")

    lines.append("## 5. All-dataset FP decision-surface preservation summary")
    lines.append("")
    ads_cols = [
        "method_label", "method_family", "n_triples", "mean_all_dataset_rank", "median_all_dataset_rank",
        "mean_prediction_agreement_with_fp", "mean_mean_jsd_to_fp", "mean_mean_abs_margin_delta", "worst_prediction_agreement_with_fp", "worst_mean_jsd_to_fp",
    ]
    lines.append(md_table(all_dataset_summary, ads_cols))
    lines.append("")

    lines.append("## 6. How to read this table")
    lines.append("")
    lines.append("- A generic baseline can win an individual metric or model; that does not automatically mean it preserves uncertainty more robustly overall.")
    lines.append("- The strongest paper claim is supported only if DPQ has better average rank, smaller worst-case boundary shift, or more wins against the best generic baseline.")
    lines.append("- If best generic methods consistently beat DPQ, revise the claim toward 'boundary-aware analysis and diagnostics' or improve DPQ selection.")
    lines.append("- Llama32-1B is a known stress case with a degenerate FP answerability boundary; report it honestly, but also inspect averages with and without that model if needed.")
    lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {out_md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal-summary-dir", default="outputs/formal/summary")
    ap.add_argument("--dataselect-summary-dir", default="outputs/formal_ext_dataselect/summary")
    ap.add_argument("--out-dir", default="outputs/formal_ext_dataselect/summary/unified_comparison")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics, boundary, squad, paths = load_inputs(args)
    write_csv(metrics, out_dir / "unified_metrics.csv")
    write_csv(boundary, out_dir / "unified_boundary_metrics.csv")
    if not squad.empty:
        write_csv(squad, out_dir / "unified_squad2_breakdown.csv")

    squad_ranked, squad_comp, squad_method_summary = make_squad_comparison(boundary)
    all_dataset_summary = make_all_dataset_summary(boundary)

    write_csv(squad_ranked, out_dir / "unified_squad2_ranked_all_methods.csv")
    write_csv(squad_comp, out_dir / "unified_squad2_best_generic_vs_dpq.csv")
    write_csv(squad_method_summary, out_dir / "unified_squad2_method_summary.csv")
    write_csv(all_dataset_summary, out_dir / "unified_all_dataset_method_summary.csv")

    build_report(
        out_dir / "unified_dpq_vs_dataselect_report.md",
        paths,
        metrics,
        boundary,
        squad_ranked,
        squad_comp,
        squad_method_summary,
        all_dataset_summary,
    )


if __name__ == "__main__":
    main()
