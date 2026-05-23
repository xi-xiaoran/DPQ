#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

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
NEW_METHODS = [
    "gptq4_dpq_confidence_only_s128",
    "gptq4_dpq_entropy_only_s128",
    "gptq4_dpq_answerability_only_s128",
    "gptq4_low_doubt_qa_s128",
    "gptq4_high_nll_qa_s128",
]
REUSED_METHODS = [
    # This existing dataselect baseline was constructed by low top-1/top-2
    # margin with entropy tie-break and is used as the margin-only component.
    "gptq4_uncertainty_only_s128",
]
REFERENCE_METHODS = ["fp"]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def expected_grid(models: list[str], methods: list[str], datasets: list[str]) -> pd.DataFrame:
    return pd.DataFrame([
        {"model_tag": m, "method": meth, "dataset": d}
        for m in models for meth in methods for d in datasets
    ])


def coverage(df: pd.DataFrame, expected: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols = ["model_tag", "method", "dataset"]
    if df.empty or not set(cols).issubset(df.columns):
        actual = pd.DataFrame(columns=cols)
    else:
        actual = df[cols].drop_duplicates().copy()
    missing = expected.merge(actual, on=cols, how="left", indicator=True)
    missing = missing[missing["_merge"] == "left_only"].drop(columns=["_merge"])
    extra = actual.merge(expected, on=cols, how="left", indicator=True)
    extra = extra[extra["_merge"] == "left_only"].drop(columns=["_merge"])
    return actual, missing, extra


def df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "None."
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            vals.append("" if pd.isna(v) else str(v).replace("|", "\\|"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-dir", default="outputs/formal_ext_components/summary")
    ap.add_argument("--metrics-csv", default="outputs/formal_ext_components/summary/component_metrics.csv")
    ap.add_argument("--dataselect-metrics-csv", default="outputs/formal_ext_dataselect/summary/dataselect_metrics.csv")
    args = ap.parse_args()

    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    df = read_csv(Path(args.metrics_csv))
    ds = read_csv(Path(args.dataselect_metrics_csv))

    expected_new = expected_grid(FORMAL_MODELS, NEW_METHODS, DATASETS)
    actual_new, missing_new, extra_new = coverage(df[df["method"].isin(NEW_METHODS)] if not df.empty and "method" in df.columns else df, expected_new)
    expected_all = expected_grid(FORMAL_MODELS, REFERENCE_METHODS + NEW_METHODS, DATASETS)
    actual_all, missing_all, extra_all = coverage(df, expected_all)

    expected_reuse = expected_grid(FORMAL_MODELS, REUSED_METHODS, DATASETS)
    actual_reuse, missing_reuse, _ = coverage(ds[ds["method"].isin(REUSED_METHODS)] if not ds.empty and "method" in ds.columns else ds, expected_reuse)

    if not actual_all.empty:
        cov_table = actual_all.groupby(["model_tag", "method"])["dataset"].nunique().unstack(fill_value=0).reset_index()
    else:
        cov_table = pd.DataFrame(columns=["model_tag", "method"] + DATASETS)

    missing_new.to_csv(summary_dir / "component_missing_new_methods.csv", index=False)
    extra_new.to_csv(summary_dir / "component_extra_new_methods.csv", index=False)
    missing_all.to_csv(summary_dir / "component_missing_with_fp.csv", index=False)
    extra_all.to_csv(summary_dir / "component_extra_with_fp.csv", index=False)
    missing_reuse.to_csv(summary_dir / "component_missing_reused_margin_only.csv", index=False)
    cov_table.to_csv(summary_dir / "component_coverage_table.csv", index=False)

    status_new = "PASS" if len(missing_new) == 0 and len(actual_new) >= len(expected_new) else "CHECK"
    status_all = "PASS" if len(missing_all) == 0 and len(actual_all) >= len(expected_all) else "CHECK"
    status_reuse = "PASS" if len(missing_reuse) == 0 and len(actual_reuse) >= len(expected_reuse) else "CHECK"

    lines: list[str] = []
    lines.append("# DPQ Component-Ablation Extension Inventory")
    lines.append("")
    lines.append("## 1. Target matrix")
    lines.append("")
    lines.append("- Formal models: 8")
    lines.append("- New component/negative-control methods to run: 5")
    lines.append("- Reused component baseline: 1 (`gptq4_uncertainty_only_s128` as margin-only)")
    lines.append("- Datasets: 3")
    lines.append("- Expected newly run triples: **120**")
    lines.append("- FP reference triples included for summary metrics: **24**")
    lines.append("")
    lines.append("## 2. Coverage status")
    lines.append("")
    lines.append("| Block | Expected | Actual | Missing | Status |")
    lines.append("|---|---:|---:|---:|---|")
    lines.append(f"| New methods only | {len(expected_new)} | {len(actual_new)} | {len(missing_new)} | {status_new} |")
    lines.append(f"| New methods + FP | {len(expected_all)} | {len(actual_all)} | {len(missing_all)} | {status_all} |")
    lines.append(f"| Reused margin-only from dataselect | {len(expected_reuse)} | {len(actual_reuse)} | {len(missing_reuse)} | {status_reuse} |")
    lines.append("")
    lines.append("## 3. Newly run methods")
    lines.append("")
    for m in NEW_METHODS:
        lines.append(f"- `{m}`")
    lines.append("")
    lines.append("## 4. Reused method")
    lines.append("")
    lines.append("- `gptq4_uncertainty_only_s128` is reused as the margin-only / low-margin component ablation because its builder ranks candidates by top-1/top-2 margin before entropy tie-breaking. It should not be re-quantized.")
    lines.append("")
    lines.append("## 5. Files")
    lines.append("")
    for name in [
        "component_metrics.csv",
        "component_squad2_breakdown.csv",
        "component_boundary_metrics.csv",
        "component_report.md",
        "component_coverage_table.csv",
        "component_missing_new_methods.csv",
    ]:
        lines.append(f"- `{summary_dir / name}`")
    lines.append("")
    lines.append("## 6. Missing new-method triples")
    lines.append("")
    lines.append(df_to_md(missing_new))
    lines.append("")
    lines.append("## 7. Missing reused margin-only triples")
    lines.append("")
    lines.append(df_to_md(missing_reuse))
    lines.append("")

    out = summary_dir / "component_inventory.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {out}")
    print("[coverage_new]", status_new, "expected", len(expected_new), "actual", len(actual_new), "missing", len(missing_new))
    print("[coverage_all]", status_all, "expected", len(expected_all), "actual", len(actual_all), "missing", len(missing_all))
    print("[coverage_reuse_margin]", status_reuse, "expected", len(expected_reuse), "actual", len(actual_reuse), "missing", len(missing_reuse))


if __name__ == "__main__":
    main()
