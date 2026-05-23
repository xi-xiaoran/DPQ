#!/usr/bin/env python3
"""Create final SQuAD2 answerability distribution figures for the DPQ paper.

This script reads the compact CSV produced by the earlier extraction step:

    data/squad2_distribution_data.csv

It does not require model checkpoints or prediction JSONL files. It creates:

  1. One 1x2 figure per model:
       - gold answerable examples: ECDF of p(answerable)
       - gold unanswerable examples: ECDF of p(answerable)
  2. One 3x2 summary figure with all three 7B/8B models.

Default comparison:
    FP vs GPTQ-WikiText vs DPQ-r75

The figures also compute and display an ECDF-area-to-FP metric
(smaller is better), so visual impressions can be backed up by a number.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_MODELS: List[str] = [
    "qwen25_7b",
    "llama31_8b_instruct",
    "mistral7b_v03",
]

MODEL_LABELS: Dict[str, str] = {
    "qwen25_7b": "Qwen2.5-7B",
    "llama31_8b_instruct": "Llama-3.1-8B",
    "mistral7b_v03": "Mistral-7B-v0.3",
}

METHOD_LABELS: Dict[str, str] = {
    "fp": "Full precision",
    "gptq4_wikitext": "GPTQ-WikiText",
    "gptq4_random_qa": "GPTQ-RandomQA",
    "gptq4_dpq_v2safe_s128_r75": "DPQ-r75",
    "gptq4_dpq_v2safe_s128_r50": "DPQ-r50",
}

# Colors are intentionally fixed for visual consistency across figures.
METHOD_STYLE: Dict[str, Dict[str, object]] = {
    "fp": {"color": "#111111", "linewidth": 2.4, "linestyle": "-"},
    "gptq4_wikitext": {"color": "#D55E00", "linewidth": 2.1, "linestyle": "--"},
    "gptq4_random_qa": {"color": "#CC79A7", "linewidth": 2.1, "linestyle": "-."},
    "gptq4_dpq_v2safe_s128_r75": {"color": "#0072B2", "linewidth": 2.4, "linestyle": "-"},
    "gptq4_dpq_v2safe_s128_r50": {"color": "#009E73", "linewidth": 2.1, "linestyle": "-"},
}


def ecdf(values: Iterable[float]) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([]), np.array([])
    arr.sort()
    y = np.arange(1, arr.size + 1, dtype=float) / arr.size
    return arr, y


def require_columns(df: pd.DataFrame, cols: List[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Available columns: {list(df.columns)}")


def load_and_filter(
    data_csv: Path,
    models: List[str],
    methods: List[str],
) -> pd.DataFrame:
    df = pd.read_csv(data_csv)
    require_columns(
        df,
        [
            "model_tag",
            "model_display",
            "method",
            "gold_answerable",
            "p_answerable",
            "correct",
            "confidence",
        ],
    )

    df = df[df["model_tag"].isin(models) & df["method"].isin(methods)].copy()
    if df.empty:
        raise ValueError("No rows left after filtering by models/methods.")

    for col in ["gold_answerable", "correct"]:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.lower().map({"true": True, "false": False})

    df["p_answerable"] = pd.to_numeric(df["p_answerable"], errors="coerce")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    return df


def summarize_coverage(df: pd.DataFrame, out_dir: Path, methods: List[str], models: List[str]) -> None:
    rows = []
    for model in models:
        for method in methods:
            sub = df[(df["model_tag"] == model) & (df["method"] == method)]
            ans = sub[sub["gold_answerable"] == True]
            unans = sub[sub["gold_answerable"] == False]
            corr = sub[sub["correct"] == True]
            wrong = sub[sub["correct"] == False]
            rows.append(
                {
                    "model_tag": model,
                    "model_display": MODEL_LABELS.get(model, model),
                    "method": method,
                    "method_label": METHOD_LABELS.get(method, method),
                    "n": len(sub),
                    "n_answerable": len(ans),
                    "n_unanswerable": len(unans),
                    "n_correct": len(corr),
                    "n_wrong": len(wrong),
                    "accuracy": float(sub["correct"].mean()) if len(sub) else np.nan,
                    "mean_p_answerable_answerable": float(ans["p_answerable"].mean()) if len(ans) else np.nan,
                    "mean_p_answerable_unanswerable": float(unans["p_answerable"].mean()) if len(unans) else np.nan,
                    "mean_confidence_correct": float(corr["confidence"].mean()) if len(corr) else np.nan,
                    "mean_confidence_wrong": float(wrong["confidence"].mean()) if len(wrong) else np.nan,
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "final_answerability_figure_coverage.csv", index=False)


def ecdf_area_to_reference(values: Iterable[float], ref_values: Iterable[float]) -> float:
    """Area between ECDFs on [0, 1]; lower means closer to FP.

    This equals the 1D Wasserstein-1 distance for empirical distributions on the
    same support interval when computed as the integral of absolute ECDF difference.
    """
    arr = np.asarray(list(values), dtype=float)
    ref = np.asarray(list(ref_values), dtype=float)
    arr = arr[np.isfinite(arr)]
    ref = ref[np.isfinite(ref)]
    if arr.size == 0 or ref.size == 0:
        return np.nan
    arr.sort()
    ref.sort()
    grid = np.unique(np.concatenate(([0.0], arr, ref, [1.0])))
    if grid.size < 2:
        return 0.0
    left = grid[:-1]
    right = grid[1:]
    widths = right - left
    # right-continuous ECDF evaluated on each interval [left_i, right_i)
    fa = np.searchsorted(arr, left, side="right") / arr.size
    fb = np.searchsorted(ref, left, side="right") / ref.size
    return float(np.sum(np.abs(fa - fb) * widths))


def compute_area_metrics(df: pd.DataFrame, models: List[str], methods: List[str]) -> pd.DataFrame:
    rows = []
    for model in models:
        for gold_answerable in [True, False]:
            ref_sub = df[
                (df["model_tag"] == model)
                & (df["method"] == "fp")
                & (df["gold_answerable"] == gold_answerable)
            ]
            ref_vals = ref_sub["p_answerable"].dropna().values
            for method in methods:
                sub = df[
                    (df["model_tag"] == model)
                    & (df["method"] == method)
                    & (df["gold_answerable"] == gold_answerable)
                ]
                vals = sub["p_answerable"].dropna().values
                area = 0.0 if method == "fp" else ecdf_area_to_reference(vals, ref_vals)
                rows.append(
                    {
                        "model_tag": model,
                        "model_display": MODEL_LABELS.get(model, model),
                        "method": method,
                        "method_label": METHOD_LABELS.get(method, method),
                        "subset": "answerable" if gold_answerable else "unanswerable",
                        "n": len(vals),
                        "ecdf_area_to_fp": area,
                    }
                )
    metrics = pd.DataFrame(rows)
    if metrics.empty:
        return metrics
    pivot = metrics.pivot_table(
        index=["model_tag", "model_display", "method", "method_label"],
        columns="subset",
        values="ecdf_area_to_fp",
        aggfunc="first",
    ).reset_index()
    pivot.columns.name = None
    if "answerable" not in pivot.columns:
        pivot["answerable"] = np.nan
    if "unanswerable" not in pivot.columns:
        pivot["unanswerable"] = np.nan
    pivot = pivot.rename(
        columns={
            "answerable": "ecdf_area_answerable_to_fp",
            "unanswerable": "ecdf_area_unanswerable_to_fp",
        }
    )
    pivot["ecdf_area_avg_to_fp"] = pivot[["ecdf_area_answerable_to_fp", "ecdf_area_unanswerable_to_fp"]].mean(axis=1)
    return pivot.sort_values(["model_tag", "method"])


def panel_title_with_metrics(
    metrics_row_map: Dict[Tuple[str, str], Dict[str, float]],
    model: str,
    methods: List[str],
    gold_answerable: bool,
) -> str:
    subset = "answerable" if gold_answerable else "unanswerable"
    prefix = "Gold Answerable" if gold_answerable else "Gold Unanswerable"
    pieces = []
    for method in methods:
        if method == "fp":
            continue
        row = metrics_row_map.get((model, method), {})
        key = f"ecdf_area_{subset}_to_fp"
        val = row.get(key, np.nan)
        if np.isfinite(val):
            pieces.append(f"{METHOD_LABELS.get(method, method)}={val:.3f}")
    if not pieces:
        return prefix
    return prefix + "\nArea to FP ↓: " + " | ".join(pieces)


def legend_label_for_method(
    metrics_row_map: Dict[Tuple[str, str], Dict[str, float]],
    model: str,
    method: str,
) -> str:
    base = METHOD_LABELS.get(method, method)
    if method == "fp":
        return base
    row = metrics_row_map.get((model, method), {})
    a = row.get("ecdf_area_answerable_to_fp", np.nan)
    u = row.get("ecdf_area_unanswerable_to_fp", np.nan)
    avg = row.get("ecdf_area_avg_to_fp", np.nan)
    if np.isfinite(a) and np.isfinite(u) and np.isfinite(avg):
        return f"{base} (A={a:.3f}, U={u:.3f}, Avg={avg:.3f})"
    return base


def draw_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    model: str,
    gold_answerable: bool,
    methods: List[str],
    metrics_row_map: Dict[Tuple[str, str], Dict[str, float]],
    show_ylabel: bool,
    include_metric_title: bool,
) -> None:
    for method in methods:
        sub = df[(df["model_tag"] == model) & (df["method"] == method) & (df["gold_answerable"] == gold_answerable)]
        x, y = ecdf(sub["p_answerable"].values)
        if x.size == 0:
            continue
        style = METHOD_STYLE.get(method, {"linewidth": 1.8, "linestyle": "-"})
        label = legend_label_for_method(metrics_row_map, model, method)
        ax.plot(x, y, label=label, **style)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.set_xlabel(r"$p(\mathrm{answerable})$", fontsize=10)
    if show_ylabel:
        ax.set_ylabel("ECDF", fontsize=10)
    if include_metric_title:
        ax.set_title(panel_title_with_metrics(metrics_row_map, model, methods, gold_answerable), fontsize=10)
    else:
        subset_name = "Answerable" if gold_answerable else "Unanswerable"
        ax.set_title(f"Gold {subset_name}", fontsize=11)

    if gold_answerable:
        ax.annotate("ideal →", xy=(0.84, 0.08), xycoords="axes fraction", fontsize=9)
    else:
        ax.annotate("← ideal", xy=(0.05, 0.08), xycoords="axes fraction", fontsize=9)


def plot_single_model(
    df: pd.DataFrame,
    model: str,
    methods: List[str],
    metrics_row_map: Dict[Tuple[str, str], Dict[str, float]],
    out_dir: Path,
    fmt: str,
    dpi: int,
) -> None:
    label = MODEL_LABELS.get(model, model)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3), sharey=True)
    draw_panel(axes[0], df, model, True, methods, metrics_row_map, show_ylabel=True, include_metric_title=True)
    draw_panel(axes[1], df, model, False, methods, metrics_row_map, show_ylabel=False, include_metric_title=True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=1, frameon=False, fontsize=8.7)
    fig.suptitle(f"SQuAD2 answerability distribution: {label}", fontsize=12, y=1.04)
    fig.tight_layout(rect=(0, 0.16, 1, 0.97))
    stem = f"answerability_distribution_{model}"
    fig.savefig(out_dir / f"{stem}.{fmt}", dpi=dpi, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_summary(
    df: pd.DataFrame,
    models: List[str],
    methods: List[str],
    metrics_row_map: Dict[Tuple[str, str], Dict[str, float]],
    out_dir: Path,
    fmt: str,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(len(models), 2, figsize=(8.8, 9.8), sharex=True, sharey=True)
    if len(models) == 1:
        axes = np.asarray([axes])

    for r, model in enumerate(models):
        draw_panel(axes[r, 0], df, model, True, methods, metrics_row_map, show_ylabel=True, include_metric_title=True)
        draw_panel(axes[r, 1], df, model, False, methods, metrics_row_map, show_ylabel=False, include_metric_title=True)
        axes[r, 0].text(
            -0.38,
            0.5,
            MODEL_LABELS.get(model, model),
            transform=axes[r, 0].transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=1, frameon=False, fontsize=8.7)
    fig.suptitle("SQuAD2 answerability distributions across 7B/8B models", fontsize=13, y=0.995)
    fig.tight_layout(rect=(0.07, 0.13, 1, 0.975))
    stem = "answerability_distribution_3model_summary"
    fig.savefig(out_dir / f"{stem}.{fmt}", dpi=dpi, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_readme(out_dir: Path, methods: List[str], baseline_method: str, ours_method: str) -> None:
    text = f"""# Final Answerability Distribution Figures

This folder contains simplified SQuAD2 answerability distribution figures for paper review and reproducibility inspection.

## Input

The script reads:

```text
data/squad2_distribution_data.csv
```

This compact CSV was extracted from existing prediction files. No model checkpoint, prediction JSONL, or Hugging Face cache is needed.

## Methods plotted

- `fp`: Full precision reference
- `{baseline_method}`: direct/generic GPTQ quantization baseline
- `{ours_method}`: DPQ-r75 main method

Current method order:

```text
{', '.join(methods)}
```

## Metrics shown on the figure

Each figure now reports an **ECDF area to FP** metric (smaller is better).
For a given subgroup (gold-answerable or gold-unanswerable), this is the area
between the method ECDF and the FP ECDF over `p(answerable) ∈ [0,1]`.
It quantifies how far the quantized answerability distribution drifts from FP.

- `A` = answerable area to FP
- `U` = unanswerable area to FP
- `Avg` = average of A and U

## Figures

- `answerability_distribution_qwen25_7b.pdf/png`
- `answerability_distribution_llama31_8b_instruct.pdf/png`
- `answerability_distribution_mistral7b_v03.pdf/png`
- `answerability_distribution_3model_summary.pdf/png`
- `final_answerability_ecdf_area_metrics.csv`

Each panel plots the ECDF of `p(answerable)`.

- Left / gold-answerable panels: mass closer to 1 is desirable.
- Right / gold-unanswerable panels: mass closer to 0 is desirable.

The goal is to visualize how generic GPTQ calibration shifts the answerability-confidence distribution and whether DPQ-r75 moves it back toward the full-precision reference.

## Re-run

From the package root:

```bash
python plot_final_answerability_figures.py
```

Optional example:

```bash
python plot_final_answerability_figures.py \
  --baseline-method gptq4_wikitext \
  --ours-method gptq4_dpq_v2safe_s128_r75 \
  --out-dir figures_final_answerability
```
"""
    (out_dir / "README_FINAL_ANSWERABILITY_FIGURES.md").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot final SQuAD2 answerability distribution figures.")
    parser.add_argument("--data-csv", type=Path, default=Path("data/squad2_distribution_data.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures_final_answerability"))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--baseline-method", default="gptq4_wikitext")
    parser.add_argument("--ours-method", default="gptq4_dpq_v2safe_s128_r75")
    parser.add_argument("--extra-methods", nargs="*", default=[])
    parser.add_argument("--format", default="pdf", choices=["pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    methods = ["fp", args.baseline_method, args.ours_method] + list(args.extra_methods)
    methods = list(dict.fromkeys(methods))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_filter(args.data_csv, args.models, methods)
    summarize_coverage(df, args.out_dir, methods, args.models)
    metrics_df = compute_area_metrics(df, args.models, methods)
    metrics_df.to_csv(args.out_dir / "final_answerability_ecdf_area_metrics.csv", index=False)
    metrics_row_map = {
        (row["model_tag"], row["method"]): row.to_dict()
        for _, row in metrics_df.iterrows()
    }

    for model in args.models:
        plot_single_model(df, model, methods, metrics_row_map, args.out_dir, args.format, args.dpi)
    plot_summary(df, args.models, methods, metrics_row_map, args.out_dir, args.format, args.dpi)
    write_readme(args.out_dir, methods, args.baseline_method, args.ours_method)

    print(f"[done] wrote figures to {args.out_dir}")
    print(f"[done] coverage: {args.out_dir / 'final_answerability_figure_coverage.csv'}")
    print(f"[done] metrics: {args.out_dir / 'final_answerability_ecdf_area_metrics.csv'}")


if __name__ == "__main__":
    main()
