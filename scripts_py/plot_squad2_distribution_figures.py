#!/usr/bin/env python3
"""Plot SQuAD2 answerability and confidence distribution figures from extracted CSV.

Each generated per-method figure contains three model rows and four diagnostic
columns. Each panel compares the current method against the full-precision (fp)
baseline for the same model.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_MODELS = ["qwen25_7b", "llama31_8b_instruct", "mistral7b_v03"]
MODEL_DISPLAY = {
    "qwen25_7b": "Qwen2.5-7B",
    "llama31_8b_instruct": "Llama-3.1-8B",
    "mistral7b_v03": "Mistral-7B-v0.3",
}

METHOD_DISPLAY = {
    "fp": "Full precision",
    "bnb_nf4": "BNB-NF4",
    "gptq4_wikitext": "GPTQ-WikiText",
    "gptq4_random_qa": "GPTQ-RandomQA",
    "gptq4_dpq_v2safe_s128_r75": "DPQ-s128-r75",
    "gptq4_dpq_v2safe_s128_r50": "DPQ-s128-r50",
    "gptq4_dpq_v2safe_s64_r50": "DPQ-s64-r50",
    "gptq4_dpq_v2safe_s256_r50": "DPQ-s256-r50",
    "gptq4_dpq_v2safe_s128_r0": "DPQ-s128-r0",
    "gptq4_dpq_v2safe_s128_r25": "DPQ-s128-r25",
    "gptq4_dpq_v2safe_s128_r100": "DPQ-s128-r100",
    "gptq4_dpq_v2safe_boundary_only_s128": "DPQ-boundary-only",
    "gptq4_dpq_v2safe_boundary_random_s128": "DPQ-boundary-random",
    "awq4_wikitext": "AWQ-WikiText",
    "awq4_random_qa": "AWQ-RandomQA",
    "awq4_dpq_v2safe_s128_r75": "AWQ-DPQ-r75",
    "awq4_dpq_v2safe_s128_r50": "AWQ-DPQ-r50",
}

COL_SPECS = [
    ("Gold answerable", "p_answerable", "gold_answerable", True, "Ideal: near 1"),
    ("Gold unanswerable", "p_answerable", "gold_answerable", False, "Ideal: near 0"),
    ("Correct predictions", "confidence", "correct", True, "Ideal: near 1"),
    ("Incorrect predictions", "confidence", "correct", False, "Ideal: near 0"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-csv", type=Path, default=Path("outputs/final_distribution_analysis/squad2_distribution_data.csv"))
    parser.add_argument("--coverage-csv", type=Path, default=Path("outputs/final_distribution_analysis/squad2_distribution_coverage.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/final_distribution_analysis/figures_by_method"))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--methods", nargs="*", default=None, help="Specific method_plot_id values to plot. Default: all complete methods except fp.")
    parser.add_argument("--include-incomplete", action="store_true", help="Plot methods that are not available for all requested models")
    parser.add_argument("--fp-method", default="fp")
    parser.add_argument("--format", nargs="+", default=["pdf", "png"], choices=["pdf", "png", "svg"])
    parser.add_argument("--max-methods", type=int, default=None, help="Limit number of methods plotted for quick smoke testing")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--min-panel-n", type=int, default=5, help="Minimum number of rows needed for a panel")
    parser.add_argument("--also-plot-overview", action="store_true", help="Also plot one overview for selected key methods")
    return parser.parse_args()


def sanitize_filename(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.+-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "method"


def display_method(method: str) -> str:
    if method in METHOD_DISPLAY:
        return METHOD_DISPLAY[method]
    if "__" in method:
        base, setting = method.split("__", 1)
        return f"{METHOD_DISPLAY.get(base, base)} ({setting})"
    return method


def bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def ecdf(values: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray([float(v) for v in values if pd.notna(v)], dtype=float)
    arr = arr[(arr >= 0.0) & (arr <= 1.0)]
    if arr.size == 0:
        return np.asarray([]), np.asarray([])
    arr.sort()
    y = np.arange(1, arr.size + 1, dtype=float) / arr.size
    return arr, y


def plot_ecdf(ax, values: Sequence[float], label: str, linewidth: float = 1.6, linestyle: str = "-") -> int:
    x, y = ecdf(values)
    if len(x) == 0:
        return 0
    ax.step(x, y, where="post", label=label, linewidth=linewidth, linestyle=linestyle)
    return len(x)


def get_methods_to_plot(df: pd.DataFrame, coverage: Optional[pd.DataFrame], models: Sequence[str], fp_method: str, methods_arg: Optional[List[str]], include_incomplete: bool) -> List[str]:
    if methods_arg:
        methods = [m for m in methods_arg if m != fp_method]
    else:
        methods = sorted(m for m in df["method_plot_id"].dropna().unique().tolist() if m != fp_method)

    if include_incomplete:
        return methods

    if coverage is not None and not coverage.empty and "complete_three_models" in coverage.columns:
        comp = coverage.copy()
        comp["complete_bool"] = bool_series(comp["complete_three_models"])
        complete_methods = set(comp.loc[comp["complete_bool"], "method_plot_id"].astype(str).tolist())
        return [m for m in methods if m in complete_methods]

    # Fallback completeness check from data rows.
    out = []
    model_set = set(models)
    for m in methods:
        present = set(df.loc[df["method_plot_id"] == m, "model_tag"].astype(str).unique().tolist())
        if model_set.issubset(present):
            out.append(m)
    return out


def subset_values(df: pd.DataFrame, model: str, method: str, value_col: str, split_col: str, split_value: bool) -> pd.Series:
    mask = (df["model_tag"].astype(str) == model) & (df["method_plot_id"].astype(str) == method)
    split = bool_series(df[split_col])
    mask = mask & (split == split_value)
    return pd.to_numeric(df.loc[mask, value_col], errors="coerce").dropna()


def plot_method_figure(df: pd.DataFrame, method: str, models: Sequence[str], fp_method: str, out_dir: Path, formats: Sequence[str], dpi: int, min_panel_n: int) -> Dict[str, object]:
    n_rows = len(models)
    n_cols = len(COL_SPECS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 2.65 * n_rows), sharex=True, sharey=True)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    method_label = display_method(method)
    fp_label = display_method(fp_method)
    panel_counts: Dict[str, int] = {}

    for r, model in enumerate(models):
        model_label = MODEL_DISPLAY.get(model, model)
        for c, (title, value_col, split_col, split_value, ideal) in enumerate(COL_SPECS):
            ax = axes[r, c]
            fp_vals = subset_values(df, model, fp_method, value_col, split_col, split_value)
            m_vals = subset_values(df, model, method, value_col, split_col, split_value)
            n_fp = plot_ecdf(ax, fp_vals, fp_label, linewidth=1.9, linestyle="--")
            n_m = plot_ecdf(ax, m_vals, method_label, linewidth=1.9, linestyle="-")
            panel_counts[f"{model}:{title}:fp"] = n_fp
            panel_counts[f"{model}:{title}:method"] = n_m
            if n_fp < min_panel_n or n_m < min_panel_n:
                ax.text(0.5, 0.5, "few/no rows", ha="center", va="center", transform=ax.transAxes, fontsize=8)
            if r == 0:
                ax.set_title(f"{title}\n{ideal}", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{model_label}\nECDF", fontsize=10)
            if r == n_rows - 1:
                ax.set_xlabel("Probability / confidence", fontsize=9)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(True, linewidth=0.35, alpha=0.45)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f"SQuAD2 answerability distribution: {method_label} vs full precision", fontsize=13)
    fig.tight_layout(rect=(0, 0.035, 1, 0.955))

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = sanitize_filename(method)
    written = []
    for fmt in formats:
        out_path = out_dir / f"{stem}.{fmt}"
        fig.savefig(out_path, bbox_inches="tight", dpi=dpi if fmt != "pdf" else None)
        written.append(out_path.as_posix())
    plt.close(fig)
    return {
        "method_plot_id": method,
        "method_display": method_label,
        "files": "|".join(written),
        "min_panel_count": min(panel_counts.values()) if panel_counts else 0,
        "max_panel_count": max(panel_counts.values()) if panel_counts else 0,
    }


def plot_overview(df: pd.DataFrame, methods: Sequence[str], models: Sequence[str], fp_method: str, out_dir: Path, formats: Sequence[str], dpi: int) -> None:
    key_methods = [m for m in methods if m in {
        "gptq4_wikitext",
        "gptq4_random_qa",
        "gptq4_dpq_v2safe_s128_r75",
        "gptq4_dpq_v2safe_s128_r50",
        "bnb_nf4",
    }]
    if not key_methods:
        return
    # Overview only for p(answerable) by gold class, averaged over visual complexity.
    n_rows = len(models)
    n_cols = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.8, 2.55 * n_rows), sharex=True, sharey=True)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    split_specs = [("Gold answerable", True), ("Gold unanswerable", False)]
    for r, model in enumerate(models):
        for c, (title, split_value) in enumerate(split_specs):
            ax = axes[r, c]
            fp_vals = subset_values(df, model, fp_method, "p_answerable", "gold_answerable", split_value)
            plot_ecdf(ax, fp_vals, display_method(fp_method), linewidth=2.0, linestyle="--")
            for method in key_methods:
                vals = subset_values(df, model, method, "p_answerable", "gold_answerable", split_value)
                plot_ecdf(ax, vals, display_method(method), linewidth=1.2)
            if r == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(f"{MODEL_DISPLAY.get(model, model)}\nECDF")
            if r == n_rows - 1:
                ax.set_xlabel("p(answerable)")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(True, linewidth=0.35, alpha=0.45)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("SQuAD2 answerability distribution overview", fontsize=13)
    fig.tight_layout(rect=(0, 0.055, 1, 0.96))
    for fmt in formats:
        fig.savefig(out_dir / f"overview_key_methods.{fmt}", bbox_inches="tight", dpi=dpi if fmt != "pdf" else None)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_csv)
    coverage = pd.read_csv(args.coverage_csv) if args.coverage_csv.exists() else None

    for col in ["gold_answerable", "correct"]:
        if col in df.columns:
            df[col] = bool_series(df[col])

    methods = get_methods_to_plot(
        df=df,
        coverage=coverage,
        models=args.models,
        fp_method=args.fp_method,
        methods_arg=args.methods,
        include_incomplete=args.include_incomplete,
    )
    if args.max_methods is not None:
        methods = methods[: args.max_methods]

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    index_rows: List[Dict[str, object]] = []
    for method in methods:
        index_rows.append(
            plot_method_figure(
                df=df,
                method=method,
                models=args.models,
                fp_method=args.fp_method,
                out_dir=out_dir,
                formats=args.format,
                dpi=args.dpi,
                min_panel_n=args.min_panel_n,
            )
        )

    if args.also_plot_overview:
        plot_overview(df=df, methods=methods, models=args.models, fp_method=args.fp_method, out_dir=out_dir, formats=args.format, dpi=args.dpi)

    index_path = out_dir / "figure_index.csv"
    with index_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["method_plot_id", "method_display", "files", "min_panel_count", "max_panel_count"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in index_rows:
            writer.writerow(row)

    readme = out_dir / "README_FIGURES.md"
    readme.write_text(
        "# SQuAD2 Distribution Figures\n\n"
        "Each per-method figure compares one method against full precision across three 7B/8B-scale models.\n\n"
        "Rows are models. Columns are: gold-answerable p(answerable), gold-unanswerable p(answerable), correct-prediction confidence, and incorrect-prediction confidence.\n\n"
        "See `figure_index.csv` for the generated files.\n",
        encoding="utf-8",
    )

    print({
        "event": "squad2_distribution_plots_done",
        "out_dir": out_dir.as_posix(),
        "num_methods_plotted": len(methods),
        "figure_index": index_path.as_posix(),
    })


if __name__ == "__main__":
    main()
