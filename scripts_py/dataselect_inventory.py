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
    "gptq4_c4_s128",
    "gptq4_task_balanced_random_s128",
    "gptq4_uncertainty_only_s128",
    "gptq4_activation_kcenter_s128",
    "gptq4_selfcalib_s128",
]
REFERENCE_METHODS = ["fp"]
ALL_METHODS = REFERENCE_METHODS + NEW_METHODS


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


def df_to_markdown_no_tabulate(df: pd.DataFrame) -> str:
    """Render a small DataFrame as a GitHub-style markdown table without tabulate.

    Pandas DataFrame.to_markdown requires the optional `tabulate` package,
    which is not always present on clean AutoDL images. This helper keeps the
    inventory script dependency-free.
    """
    if df.empty:
        return "None."
    cols = list(df.columns)
    rows = []
    rows.append("| " + " | ".join(str(c) for c in cols) + " |")
    rows.append("| " + " | ".join("---" for _ in cols) + " |")
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                vals.append("")
            else:
                vals.append(str(v).replace("|", "\\|"))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-dir", default="outputs/formal_ext_dataselect/summary")
    ap.add_argument("--metrics-csv", default="outputs/formal_ext_dataselect/summary/dataselect_metrics.csv")
    args = ap.parse_args()

    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    df = read_csv(Path(args.metrics_csv))

    expected_new = expected_grid(FORMAL_MODELS, NEW_METHODS, DATASETS)
    actual_new, missing_new, extra_new = coverage(df[df["method"].isin(NEW_METHODS)] if not df.empty and "method" in df.columns else df, expected_new)
    expected_all = expected_grid(FORMAL_MODELS, ALL_METHODS, DATASETS)
    actual_all, missing_all, extra_all = coverage(df, expected_all)

    # Per-method/model coverage table for the methods that matter.
    if not actual_all.empty:
        cov_table = (
            actual_all.groupby(["model_tag", "method"])["dataset"]
            .nunique()
            .unstack(fill_value=0)
            .reset_index()
        )
    else:
        cov_table = pd.DataFrame(columns=["model_tag", "method"] + DATASETS)

    missing_new.to_csv(summary_dir / "dataselect_missing_new_methods.csv", index=False)
    extra_new.to_csv(summary_dir / "dataselect_extra_new_methods.csv", index=False)
    missing_all.to_csv(summary_dir / "dataselect_missing_with_fp.csv", index=False)
    extra_all.to_csv(summary_dir / "dataselect_extra_with_fp.csv", index=False)
    cov_table.to_csv(summary_dir / "dataselect_coverage_table.csv", index=False)

    lines: list[str] = []
    lines.append("# DPQ Data-Selection Baseline Extension Inventory")
    lines.append("")
    lines.append("## 1. Target matrix")
    lines.append("")
    lines.append("- Formal models: 8")
    lines.append("- New pre-quantization data-selection baselines: 5")
    lines.append("- Datasets: 3")
    lines.append("- Expected new-method triples: **120**")
    lines.append("- FP reference triples included for summary metrics: **24**")
    lines.append("")
    lines.append("## 2. Coverage status")
    lines.append("")
    lines.append("| Block | Expected | Actual | Missing | Status |")
    lines.append("|---|---:|---:|---:|---|")
    status_new = "PASS" if len(missing_new) == 0 and len(actual_new) >= len(expected_new) else "CHECK"
    status_all = "PASS" if len(missing_all) == 0 and len(actual_all) >= len(expected_all) else "CHECK"
    lines.append(f"| New methods only | {len(expected_new)} | {len(actual_new)} | {len(missing_new)} | {status_new} |")
    lines.append(f"| New methods + FP | {len(expected_all)} | {len(actual_all)} | {len(missing_all)} | {status_all} |")
    lines.append("")
    lines.append("## 3. Methods")
    lines.append("")
    for m in NEW_METHODS:
        lines.append(f"- `{m}`")
    lines.append("")
    lines.append("## 4. Files")
    lines.append("")
    for name in [
        "dataselect_metrics.csv",
        "dataselect_squad2_breakdown.csv",
        "dataselect_boundary_metrics.csv",
        "dataselect_report.md",
        "dataselect_coverage_table.csv",
        "dataselect_missing_new_methods.csv",
    ]:
        lines.append(f"- `{summary_dir / name}`")
    lines.append("")
    if len(missing_new) > 0:
        lines.append("## 5. Missing new-method triples")
        lines.append("")
        lines.append(df_to_markdown_no_tabulate(missing_new))
        lines.append("")
    else:
        lines.append("## 5. Missing new-method triples")
        lines.append("")
        lines.append("None.")
        lines.append("")

    out = summary_dir / "dataselect_inventory.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {out}")
    print("[coverage_new]", status_new, "expected", len(expected_new), "actual", len(actual_new), "missing", len(missing_new))
    print("[coverage_all]", status_all, "expected", len(expected_all), "actual", len(actual_all), "missing", len(missing_all))


if __name__ == "__main__":
    main()
