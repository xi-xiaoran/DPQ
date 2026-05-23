#!/usr/bin/env python3
"""Aggregate post-hoc score calibration results into paper-ready summaries.

This script is intentionally read-only with respect to experiment outputs. It does not
run models, fit calibrators, or modify predictions. It reads score-space post-hoc
metrics, direct boundary metrics, and sanity-check outputs, then writes compact CSVs
and a Markdown report.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

CALIBRATOR_SUFFIXES = [
    "adaptive_temp",
    "option_bias",
    "vector",
    "matrix",
    "dirichlet",
    "isotonic",
]
FLEXIBLE_FAMILIES = {"vector", "matrix", "dirichlet", "isotonic"}
MILD_FAMILIES = {"adaptive_temp", "option_bias"}
BASE_METHOD_ORDER = [
    "gptq4_random_qa",
    "gptq4_wikitext",
    "gptq4_dpq_v2safe_s128_r75",
]
FAMILY_ORDER = ["adaptive_temp", "option_bias", "vector", "matrix", "dirichlet", "isotonic"]


def read_csv_if_exists(path: Path, required: bool = False) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        if required:
            raise FileNotFoundError(f"Missing or empty required file: {path}")
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        if required:
            raise
        return pd.DataFrame()


def infer_family_and_base(method: str) -> Tuple[str, str]:
    for fam in CALIBRATOR_SUFFIXES:
        suffix = "_" + fam
        if method.endswith(suffix):
            return fam, method[: -len(suffix)]
    return "base", method


def add_family_base(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "method" not in df.columns:
        return df.copy()
    out = df.copy()
    fb = out["method"].astype(str).map(infer_family_and_base)
    out["posthoc_family"] = [x[0] for x in fb]
    out["base_method"] = [x[1] for x in fb]
    out["is_posthoc"] = out["posthoc_family"] != "base"
    return out


def safe_mean(s: pd.Series) -> float:
    s = pd.to_numeric(s, errors="coerce")
    if s.dropna().empty:
        return float("nan")
    return float(s.mean())


def safe_median(s: pd.Series) -> float:
    s = pd.to_numeric(s, errors="coerce")
    if s.dropna().empty:
        return float("nan")
    return float(s.median())


def fmt(x, nd: int = 4) -> str:
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return ""
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def to_md(df: pd.DataFrame, max_rows: int = 40, floatfmt: int = 4) -> str:
    if df.empty:
        return "_(empty)_"
    show = df.head(max_rows).copy()
    for c in show.columns:
        if pd.api.types.is_float_dtype(show[c]) or pd.api.types.is_numeric_dtype(show[c]):
            show[c] = show[c].map(lambda v: fmt(v, floatfmt))
    return show.to_markdown(index=False)


def choose_boundary_csv(primary: Path, debug: Path) -> Path:
    if primary.exists() and primary.stat().st_size > 20:
        return primary
    if debug.exists() and debug.stat().st_size > 20:
        return debug
    return primary


def compute_delta_vs_base(df: pd.DataFrame, metric_cols: Sequence[str], key_cols: Sequence[str]) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    post = df[df["is_posthoc"]].copy()
    base = df[~df["is_posthoc"]].copy()
    if post.empty or base.empty:
        return post

    keep_cols = list(key_cols) + ["base_method"] + list(metric_cols)
    base = base[[c for c in keep_cols if c in base.columns]].copy()
    ren = {c: f"base_{c}" for c in metric_cols if c in base.columns}
    base = base.rename(columns=ren)
    merged = post.merge(base, on=list(key_cols) + ["base_method"], how="left")
    for c in metric_cols:
        if c in merged.columns and f"base_{c}" in merged.columns:
            merged[f"delta_{c}"] = pd.to_numeric(merged[c], errors="coerce") - pd.to_numeric(
                merged[f"base_{c}"], errors="coerce"
            )
            if c in {"boundary_acc_deviation_from_fp", "boundary_rate_deviation_from_fp", "mean_jsd_to_fp", "mean_abs_margin_delta", "mean_abs_confidence_delta", "aurc", "ece", "adaptive_ece", "nll", "brier"}:
                # Negative delta is better for lower-is-better metrics.
                merged[f"improvement_{c}"] = -merged[f"delta_{c}"]
            elif c in {"prediction_agreement_with_fp", "margin_corr_with_fp", "accuracy", "method_accuracy", "error_auroc"}:
                merged[f"improvement_{c}"] = merged[f"delta_{c}"]
    return merged


def summarize_by_family(metrics_delta: pd.DataFrame, boundary_delta: pd.DataFrame, sanity_family: pd.DataFrame, flags: pd.DataFrame, boundary_flags: pd.DataFrame) -> pd.DataFrame:
    rows = []
    families = [f for f in FAMILY_ORDER if (not metrics_delta.empty and f in set(metrics_delta["posthoc_family"])) or (not boundary_delta.empty and f in set(boundary_delta["posthoc_family"]))]
    flag_counts = {}
    if not flags.empty and "family" in flags.columns:
        flag_counts = flags.groupby("family").size().to_dict()
    bflag_counts = {}
    if not boundary_flags.empty and "family" in boundary_flags.columns:
        bflag_counts = boundary_flags.groupby("family").size().to_dict()

    sanity_index: Dict[str, dict] = {}
    if not sanity_family.empty:
        fam_col = "family" if "family" in sanity_family.columns else "posthoc_family"
        for _, r in sanity_family.iterrows():
            sanity_index[str(r.get(fam_col))] = r.to_dict()

    for fam in families:
        md = metrics_delta[metrics_delta["posthoc_family"] == fam] if not metrics_delta.empty else pd.DataFrame()
        bd = boundary_delta[boundary_delta["posthoc_family"] == fam] if not boundary_delta.empty else pd.DataFrame()
        sr = sanity_index.get(fam, {})
        row = {
            "family": fam,
            "type": "mild" if fam in MILD_FAMILIES else "flexible",
            "n_metric_rows": len(md),
            "n_boundary_rows": len(bd),
            "mean_accuracy_delta": safe_mean(md.get("delta_accuracy", pd.Series(dtype=float))),
            "median_accuracy_delta": safe_median(md.get("delta_accuracy", pd.Series(dtype=float))),
            "mean_ece_improvement": safe_mean(md.get("improvement_ece", pd.Series(dtype=float))),
            "mean_adaptive_ece_improvement": safe_mean(md.get("improvement_adaptive_ece", pd.Series(dtype=float))),
            "mean_nll_improvement": safe_mean(md.get("improvement_nll", pd.Series(dtype=float))),
            "mean_aurc_improvement": safe_mean(md.get("improvement_aurc", pd.Series(dtype=float))),
            "mean_unknown_false_answer_delta": safe_mean(md.get("delta_unknown_false_answer_rate", pd.Series(dtype=float))),
            "mean_pred_agreement_delta": safe_mean(bd.get("delta_prediction_agreement_with_fp", pd.Series(dtype=float))),
            "mean_jsd_improvement": safe_mean(bd.get("improvement_mean_jsd_to_fp", pd.Series(dtype=float))),
            "mean_margin_delta_improvement": safe_mean(bd.get("improvement_mean_abs_margin_delta", pd.Series(dtype=float))),
            "mean_boundary_acc_dev_improvement": safe_mean(bd.get("improvement_boundary_acc_deviation_from_fp", pd.Series(dtype=float))),
            "mean_boundary_rate_dev_improvement": safe_mean(bd.get("improvement_boundary_rate_deviation_from_fp", pd.Series(dtype=float))),
            "mean_pred_flip_rate": sr.get("mean_pred_flip_rate", float("nan")),
            "mean_correctness_flip_rate": sr.get("mean_correctness_flip_rate", float("nan")),
            "mean_majority_pred_frac": sr.get("mean_posthoc_majority_pred_frac", float("nan")),
            "max_majority_pred_frac": sr.get("max_posthoc_majority_pred_frac", float("nan")),
            "heuristic_flag_count": flag_counts.get(fam, 0),
            "boundary_flag_count": bflag_counts.get(fam, 0),
        }
        # Conservative verdict.
        flip = pd.to_numeric(pd.Series([row["mean_pred_flip_rate"]]), errors="coerce").iloc[0]
        maxmaj = pd.to_numeric(pd.Series([row["max_majority_pred_frac"]]), errors="coerce").iloc[0]
        jsd_imp = row["mean_jsd_improvement"]
        bdev_imp = row["mean_boundary_acc_dev_improvement"]
        ece_imp = row["mean_ece_improvement"]
        if fam == "adaptive_temp":
            row["interpretation"] = "confidence polishing; does not repair decisions/boundaries"
        elif fam == "option_bias":
            row["interpretation"] = "cheap bias correction; mixed effects, moderate decision changes"
        elif (not math.isnan(flip) and flip > 0.20) or (not math.isnan(maxmaj) and maxmaj >= 0.98):
            row["interpretation"] = "too flexible; often changes decision surface/collapses predictions"
        elif (not math.isnan(ece_imp) and ece_imp > 0) and (not math.isnan(jsd_imp) and jsd_imp >= 0) and (not math.isnan(bdev_imp) and bdev_imp >= 0):
            row["interpretation"] = "potentially complementary"
        else:
            row["interpretation"] = "mixed/unstable"
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_by_base_and_family(metrics_delta: pd.DataFrame, boundary_delta: pd.DataFrame) -> pd.DataFrame:
    if metrics_delta.empty:
        return pd.DataFrame()
    merged = metrics_delta.copy()
    bcols = [
        "model_tag", "dataset", "method", "prediction_agreement_with_fp", "mean_jsd_to_fp",
        "mean_abs_margin_delta", "boundary_acc_deviation_from_fp", "boundary_rate_deviation_from_fp",
        "delta_prediction_agreement_with_fp", "improvement_mean_jsd_to_fp",
        "improvement_mean_abs_margin_delta", "improvement_boundary_acc_deviation_from_fp",
        "improvement_boundary_rate_deviation_from_fp",
        "fp_pred_A_rate", "method_pred_A_rate", "pred_A_rate_delta_vs_fp",
    ]
    if not boundary_delta.empty:
        merged = merged.merge(boundary_delta[[c for c in bcols if c in boundary_delta.columns]], on=["model_tag", "dataset", "method"], how="left")
    rows = []
    for (base, fam), g in merged.groupby(["base_method", "posthoc_family"], dropna=False):
        rows.append({
            "base_method": base,
            "family": fam,
            "n": len(g),
            "mean_accuracy_delta": safe_mean(g.get("delta_accuracy", pd.Series(dtype=float))),
            "mean_ece_improvement": safe_mean(g.get("improvement_ece", pd.Series(dtype=float))),
            "mean_adaptive_ece_improvement": safe_mean(g.get("improvement_adaptive_ece", pd.Series(dtype=float))),
            "mean_nll_improvement": safe_mean(g.get("improvement_nll", pd.Series(dtype=float))),
            "mean_aurc_improvement": safe_mean(g.get("improvement_aurc", pd.Series(dtype=float))),
            "mean_unknown_false_answer_delta": safe_mean(g.get("delta_unknown_false_answer_rate", pd.Series(dtype=float))),
            "mean_pred_agreement_delta": safe_mean(g.get("delta_prediction_agreement_with_fp", pd.Series(dtype=float))),
            "mean_jsd_improvement": safe_mean(g.get("improvement_mean_jsd_to_fp", pd.Series(dtype=float))),
            "mean_margin_delta_improvement": safe_mean(g.get("improvement_mean_abs_margin_delta", pd.Series(dtype=float))),
            "mean_boundary_acc_dev_improvement": safe_mean(g.get("improvement_boundary_acc_deviation_from_fp", pd.Series(dtype=float))),
            "mean_boundary_rate_dev_improvement": safe_mean(g.get("improvement_boundary_rate_deviation_from_fp", pd.Series(dtype=float))),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["base_order"] = out["base_method"].map({m: i for i, m in enumerate(BASE_METHOD_ORDER)}).fillna(99)
        out["fam_order"] = out["family"].map({m: i for i, m in enumerate(FAMILY_ORDER)}).fillna(99)
        out = out.sort_values(["base_order", "fam_order", "base_method", "family"]).drop(columns=["base_order", "fam_order"])
    return out


def summarize_squad2(metrics_df: pd.DataFrame, boundary_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame()
    m = metrics_df[(metrics_df["dataset"] == "squad2_answerability") & (metrics_df["is_posthoc"])].copy()
    if m.empty:
        return pd.DataFrame()
    b = boundary_df[(boundary_df["dataset"] == "squad2_answerability") & (boundary_df["is_posthoc"])] if not boundary_df.empty else pd.DataFrame()
    bcols = [
        "model_tag", "dataset", "method", "prediction_agreement_with_fp", "mean_jsd_to_fp",
        "mean_abs_margin_delta", "boundary_acc_deviation_from_fp", "boundary_rate_deviation_from_fp",
        "fp_pred_A_rate", "method_pred_A_rate", "pred_A_rate_delta_vs_fp",
        "unknown_false_answer_rate", "fp_unknown_false_answer_rate",
    ]
    if not b.empty:
        m = m.merge(b[[c for c in bcols if c in b.columns]], on=["model_tag", "dataset", "method"], how="left", suffixes=("", "_boundary"))
    rows = []
    for (base, fam), g in m.groupby(["base_method", "posthoc_family"], dropna=False):
        rows.append({
            "base_method": base,
            "family": fam,
            "n": len(g),
            "mean_accuracy": safe_mean(g.get("accuracy", pd.Series(dtype=float))),
            "mean_ece": safe_mean(g.get("ece", pd.Series(dtype=float))),
            "mean_adaptive_ece": safe_mean(g.get("adaptive_ece", pd.Series(dtype=float))),
            "mean_aurc": safe_mean(g.get("aurc", pd.Series(dtype=float))),
            "mean_unknown_false_answer_rate": safe_mean(g.get("unknown_false_answer_rate", pd.Series(dtype=float))),
            "mean_prediction_agreement_with_fp": safe_mean(g.get("prediction_agreement_with_fp", pd.Series(dtype=float))),
            "mean_jsd_to_fp": safe_mean(g.get("mean_jsd_to_fp", pd.Series(dtype=float))),
            "mean_abs_margin_delta": safe_mean(g.get("mean_abs_margin_delta", pd.Series(dtype=float))),
            "mean_boundary_acc_deviation_from_fp": safe_mean(g.get("boundary_acc_deviation_from_fp", pd.Series(dtype=float))),
            "mean_boundary_rate_deviation_from_fp": safe_mean(g.get("boundary_rate_deviation_from_fp", pd.Series(dtype=float))),
            "mean_abs_pred_A_rate_delta_vs_fp": safe_mean(g.get("pred_A_rate_delta_vs_fp", pd.Series(dtype=float)).abs() if "pred_A_rate_delta_vs_fp" in g.columns else pd.Series(dtype=float)),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["base_order"] = out["base_method"].map({m: i for i, m in enumerate(BASE_METHOD_ORDER)}).fillna(99)
        out["fam_order"] = out["family"].map({m: i for i, m in enumerate(FAMILY_ORDER)}).fillna(99)
        out = out.sort_values(["base_order", "fam_order", "base_method", "family"]).drop(columns=["base_order", "fam_order"])
    return out


def compare_randomqa_dpq_squad2(squad2_summary: pd.DataFrame) -> pd.DataFrame:
    if squad2_summary.empty:
        return pd.DataFrame()
    rows = []
    rand = squad2_summary[squad2_summary["base_method"] == "gptq4_random_qa"].set_index("family")
    dpq = squad2_summary[squad2_summary["base_method"] == "gptq4_dpq_v2safe_s128_r75"].set_index("family")
    for fam in FAMILY_ORDER:
        if fam not in rand.index or fam not in dpq.index:
            continue
        r = rand.loc[fam]
        d = dpq.loc[fam]
        rows.append({
            "family": fam,
            "randomqa_acc": r.get("mean_accuracy"),
            "dpq_acc": d.get("mean_accuracy"),
            "dpq_minus_randomqa_acc": d.get("mean_accuracy") - r.get("mean_accuracy"),
            "randomqa_boundary_dev": r.get("mean_boundary_acc_deviation_from_fp"),
            "dpq_boundary_dev": d.get("mean_boundary_acc_deviation_from_fp"),
            "dpq_boundary_dev_minus_randomqa": d.get("mean_boundary_acc_deviation_from_fp") - r.get("mean_boundary_acc_deviation_from_fp"),
            "randomqa_jsd": r.get("mean_jsd_to_fp"),
            "dpq_jsd": d.get("mean_jsd_to_fp"),
            "dpq_jsd_minus_randomqa": d.get("mean_jsd_to_fp") - r.get("mean_jsd_to_fp"),
            "randomqa_agreement": r.get("mean_prediction_agreement_with_fp"),
            "dpq_agreement": d.get("mean_prediction_agreement_with_fp"),
            "dpq_agreement_minus_randomqa": d.get("mean_prediction_agreement_with_fp") - r.get("mean_prediction_agreement_with_fp"),
        })
    return pd.DataFrame(rows)


def write_report(
    out_path: Path,
    family_summary: pd.DataFrame,
    base_family_summary: pd.DataFrame,
    squad2_summary: pd.DataFrame,
    randomqa_vs_dpq: pd.DataFrame,
    metrics_df: pd.DataFrame,
    boundary_df: pd.DataFrame,
    sanity_family: pd.DataFrame,
    flags: pd.DataFrame,
    boundary_flags: pd.DataFrame,
    boundary_source: Path,
):
    lines: List[str] = []
    lines.append("# Post-hoc Score Calibration Aggregate Report")
    lines.append("")
    lines.append("## Coverage")
    lines.append("")
    lines.append(f"- Score metrics rows: {len(metrics_df)}")
    lines.append(f"- Boundary metrics rows: {len(boundary_df)}")
    lines.append(f"- Boundary source: `{boundary_source}`")
    lines.append(f"- Sanity family rows: {len(sanity_family)}")
    lines.append(f"- Heuristic flag rows: {len(flags)}")
    lines.append(f"- Boundary flag rows: {len(boundary_flags)}")
    lines.append("")
    lines.append("## Main interpretation")
    lines.append("")
    lines.append(
        "Score-space post-hoc calibration is **not a uniform substitute** for DPQ. "
        "Mild calibrators such as adaptive temperature mainly polish confidence and usually do not change argmax decisions, "
        "so they cannot repair an already-shifted answerability boundary. Option-bias correction is a cheap and sometimes useful control, "
        "but it can still change decisions. Flexible mappings such as vector/matrix/Dirichlet/isotonic are strong controls, "
        "yet sanity checks should be reported because they often produce large decision flips or prediction collapse."
    )
    lines.append("")
    lines.append("## Family-level aggregate")
    lines.append("")
    if not family_summary.empty:
        show_cols = [
            "family", "type", "n_metric_rows", "mean_accuracy_delta", "mean_ece_improvement",
            "mean_pred_agreement_delta", "mean_jsd_improvement", "mean_boundary_acc_dev_improvement",
            "mean_pred_flip_rate", "max_majority_pred_frac", "heuristic_flag_count", "interpretation",
        ]
        lines.append(to_md(family_summary[[c for c in show_cols if c in family_summary.columns]], max_rows=20))
    else:
        lines.append("_(family summary unavailable)_")
    lines.append("")
    lines.append("## Base method × post-hoc family summary")
    lines.append("")
    if not base_family_summary.empty:
        show_cols = [
            "base_method", "family", "n", "mean_accuracy_delta", "mean_ece_improvement",
            "mean_pred_agreement_delta", "mean_jsd_improvement", "mean_boundary_acc_dev_improvement",
            "mean_boundary_rate_dev_improvement",
        ]
        lines.append(to_md(base_family_summary[[c for c in show_cols if c in base_family_summary.columns]], max_rows=40))
    else:
        lines.append("_(base/family summary unavailable)_")
    lines.append("")
    lines.append("## SQuAD2 answerability-boundary summary")
    lines.append("")
    if not squad2_summary.empty:
        show_cols = [
            "base_method", "family", "n", "mean_accuracy", "mean_ece",
            "mean_unknown_false_answer_rate", "mean_prediction_agreement_with_fp", "mean_jsd_to_fp",
            "mean_boundary_acc_deviation_from_fp", "mean_boundary_rate_deviation_from_fp",
            "mean_abs_pred_A_rate_delta_vs_fp",
        ]
        lines.append(to_md(squad2_summary[[c for c in show_cols if c in squad2_summary.columns]], max_rows=40))
    else:
        lines.append("_(SQuAD2 summary unavailable)_")
    lines.append("")
    lines.append("## DPQ+posthoc vs RandomQA+posthoc on SQuAD2")
    lines.append("")
    lines.append(
        "Negative values in `dpq_boundary_dev_minus_randomqa` and `dpq_jsd_minus_randomqa` favor DPQ; "
        "positive values in `dpq_agreement_minus_randomqa` favor DPQ."
    )
    lines.append("")
    if not randomqa_vs_dpq.empty:
        lines.append(to_md(randomqa_vs_dpq, max_rows=20))
    else:
        lines.append("_(comparison unavailable)_")
    lines.append("")
    lines.append("## Suggested paper wording")
    lines.append("")
    lines.append(
        "> Post-hoc score calibration is complementary to DPQ in principle, but the two address different failure modes. "
        "Adaptive/temperature-like calibration can polish confidence without changing decisions, whereas it cannot recover a shifted answerability boundary. "
        "More flexible score mappings can improve apparent accuracy or calibration metrics, but sanity checks show that they often alter a large fraction of decisions or collapse prediction distributions. "
        "Thus, post-hoc calibration is not a reliable substitute for pre-quantization boundary-preserving calibration; DPQ remains necessary, and mild post-hoc calibration can be applied as an optional refinement."
    )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-csv", required=True)
    ap.add_argument("--boundary-csv", required=True)
    ap.add_argument("--boundary-debug-csv", required=True)
    ap.add_argument("--squad2-breakdown-csv", required=False)
    ap.add_argument("--sanity-family-csv", required=False)
    ap.add_argument("--sanity-flags-csv", required=False)
    ap.add_argument("--sanity-boundary-flags-csv", required=False)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = add_family_base(read_csv_if_exists(Path(args.metrics_csv), required=True))
    boundary_source = choose_boundary_csv(Path(args.boundary_csv), Path(args.boundary_debug_csv))
    boundary = add_family_base(read_csv_if_exists(boundary_source, required=True))
    sanity_family = read_csv_if_exists(Path(args.sanity_family_csv)) if args.sanity_family_csv else pd.DataFrame()
    flags = read_csv_if_exists(Path(args.sanity_flags_csv)) if args.sanity_flags_csv else pd.DataFrame()
    boundary_flags = read_csv_if_exists(Path(args.sanity_boundary_flags_csv)) if args.sanity_boundary_flags_csv else pd.DataFrame()

    metric_cols = [
        "accuracy", "ece", "adaptive_ece", "nll", "brier", "error_auroc", "aurc",
        "unknown_false_answer_rate",
    ]
    boundary_cols = [
        "method_accuracy", "prediction_agreement_with_fp", "mean_jsd_to_fp",
        "mean_abs_confidence_delta", "mean_abs_margin_delta", "margin_corr_with_fp",
        "boundary_acc_deviation_from_fp", "boundary_rate_deviation_from_fp",
        "pred_A_rate_delta_vs_fp",
    ]

    metrics_delta = compute_delta_vs_base(metrics, [c for c in metric_cols if c in metrics.columns], ["model_tag", "dataset"])
    boundary_delta = compute_delta_vs_base(boundary, [c for c in boundary_cols if c in boundary.columns], ["model_tag", "dataset"])

    family_summary = summarize_by_family(metrics_delta, boundary_delta, sanity_family, flags, boundary_flags)
    base_family_summary = summarize_by_base_and_family(metrics_delta, boundary_delta)
    squad2_summary = summarize_squad2(metrics, boundary)
    randomqa_vs_dpq = compare_randomqa_dpq_squad2(squad2_summary)

    # Save outputs.
    metrics_delta.to_csv(out_dir / "posthoc_metric_deltas_vs_base.csv", index=False)
    boundary_delta.to_csv(out_dir / "posthoc_boundary_deltas_vs_base.csv", index=False)
    family_summary.to_csv(out_dir / "posthoc_family_aggregate_summary.csv", index=False)
    base_family_summary.to_csv(out_dir / "posthoc_base_method_family_summary.csv", index=False)
    squad2_summary.to_csv(out_dir / "posthoc_squad2_boundary_summary.csv", index=False)
    randomqa_vs_dpq.to_csv(out_dir / "posthoc_squad2_dpq_vs_randomqa.csv", index=False)

    write_report(
        out_dir / "posthoc_aggregate_report.md",
        family_summary,
        base_family_summary,
        squad2_summary,
        randomqa_vs_dpq,
        metrics,
        boundary,
        sanity_family,
        flags,
        boundary_flags,
        boundary_source,
    )

    print(f"[saved] {out_dir / 'posthoc_metric_deltas_vs_base.csv'}")
    print(f"[saved] {out_dir / 'posthoc_boundary_deltas_vs_base.csv'}")
    print(f"[saved] {out_dir / 'posthoc_family_aggregate_summary.csv'}")
    print(f"[saved] {out_dir / 'posthoc_base_method_family_summary.csv'}")
    print(f"[saved] {out_dir / 'posthoc_squad2_boundary_summary.csv'}")
    print(f"[saved] {out_dir / 'posthoc_squad2_dpq_vs_randomqa.csv'}")
    print(f"[saved] {out_dir / 'posthoc_aggregate_report.md'}")


if __name__ == "__main__":
    main()
