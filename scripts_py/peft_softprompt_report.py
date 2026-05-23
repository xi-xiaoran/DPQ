from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dpq.io import read_jsonl, safe_name
from dpq.metrics import summarize_predictions, js_divergence


def find_base_file(model_tag: str, method: str, dataset: str) -> Path | None:
    candidates = [
        Path("outputs/formal/predictions") / safe_name(model_tag) / safe_name(method) / f"{safe_name(dataset)}.jsonl",
        Path("outputs/formal_ext_datasets/predictions") / safe_name(model_tag) / safe_name(method) / f"{safe_name(dataset)}.jsonl",
        Path("outputs/formal_ext_awq/predictions") / safe_name(model_tag) / safe_name(method) / f"{safe_name(dataset)}.jsonl",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def summarize_file(path: Path) -> dict[str, Any]:
    rows = read_jsonl(path)
    return summarize_predictions(rows)


def align_rows(post_rows, base_rows):
    b = {r.get("id"): r for r in base_rows}
    pairs = [(r, b.get(r.get("id"))) for r in post_rows if r.get("id") in b]
    return [(a, c) for a, c in pairs if c is not None]


def fp_behavior(post_path: Path, base_method: str) -> dict[str, float]:
    rows = read_jsonl(post_path)
    fp_path = find_base_file(rows[0]["model_tag"], "fp", rows[0]["dataset"]) if rows else None
    if not fp_path:
        return {"fp_agreement": float("nan"), "jsd_to_fp": float("nan")}
    fp_rows = read_jsonl(fp_path)
    pairs = align_rows(rows, fp_rows)
    if not pairs:
        return {"fp_agreement": float("nan"), "jsd_to_fp": float("nan")}
    agr = []
    jsd = []
    for r, f in pairs:
        agr.append(1.0 if int(r.get("pred_idx", -1)) == int(f.get("pred_idx", -2)) else 0.0)
        jsd.append(js_divergence(r.get("probs", []), f.get("probs", [])))
    return {"fp_agreement": float(np.mean(agr)), "jsd_to_fp": float(np.nanmean(jsd))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/formal_ext_peft_softprompt")
    args = ap.parse_args()
    root = Path(args.root)
    pred_root = root / "predictions"
    out_dir = root / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    pair_rows = []
    for path in sorted(pred_root.glob("*/*/*.jsonl")):
        pr = read_jsonl(path)
        if not pr:
            continue
        first = pr[0]
        method = first["method"]
        base_method = method.replace("_peft_softprompt", "")
        model_tag = first["model_tag"]
        dataset = first["dataset"]
        summ = summarize_predictions(pr)
        beh = fp_behavior(path, base_method)
        row = {"model_tag": model_tag, "dataset": dataset, "method": method, "base_method": base_method, **summ, **beh}
        rows.append(row)
        base_path = find_base_file(model_tag, base_method, dataset)
        if base_path:
            bs = summarize_file(base_path)
            base_beh = fp_behavior(base_path, base_method)
            pair_rows.append({
                "model_tag": model_tag,
                "dataset": dataset,
                "base_method": base_method,
                "posthoc_method": method,
                "base_accuracy": bs.get("accuracy", np.nan),
                "post_accuracy": summ.get("accuracy", np.nan),
                "accuracy_delta": summ.get("accuracy", np.nan) - bs.get("accuracy", np.nan),
                "base_ece": bs.get("ece", np.nan),
                "post_ece": summ.get("ece", np.nan),
                "ece_improvement": bs.get("ece", np.nan) - summ.get("ece", np.nan),
                "base_nll": bs.get("nll", np.nan),
                "post_nll": summ.get("nll", np.nan),
                "nll_improvement": bs.get("nll", np.nan) - summ.get("nll", np.nan),
                "base_brier": bs.get("brier", np.nan),
                "post_brier": summ.get("brier", np.nan),
                "brier_improvement": bs.get("brier", np.nan) - summ.get("brier", np.nan),
                "base_fp_agreement": base_beh.get("fp_agreement", np.nan),
                "post_fp_agreement": beh.get("fp_agreement", np.nan),
                "fp_agreement_delta": beh.get("fp_agreement", np.nan) - base_beh.get("fp_agreement", np.nan),
            })
    df = pd.DataFrame(rows)
    pair = pd.DataFrame(pair_rows)
    df.to_csv(out_dir / "peft_softprompt_metrics.csv", index=False)
    pair.to_csv(out_dir / "peft_softprompt_pairwise_gain.csv", index=False)
    if not pair.empty:
        group = pair.groupby(["base_method", "dataset"], dropna=False).agg(
            n=("accuracy_delta", "size"),
            mean_accuracy_delta=("accuracy_delta", "mean"),
            mean_ece_improvement=("ece_improvement", "mean"),
            mean_nll_improvement=("nll_improvement", "mean"),
            mean_brier_improvement=("brier_improvement", "mean"),
            mean_fp_agreement_delta=("fp_agreement_delta", "mean"),
        ).reset_index()
    else:
        group = pd.DataFrame()
    group.to_csv(out_dir / "peft_softprompt_group_summary.csv", index=False)
    md = []
    md.append("# PEFT Soft-Prompt Post-Calibration Report\n")
    md.append("This report summarizes a faithful prompt-tuning style post-calibration baseline: quantized model weights are frozen, a continuous soft prompt is optimized with AdamW, and evaluation is performed on a held-out split. The implementation uses manual prompt tuning equivalent to PEFT prompt tuning to avoid extra dependency/version friction.\n")
    md.append("\n## Coverage\n")
    md.append(f"- Prediction rows/files: {len(df)} method-dataset-model files\n")
    md.append(f"- Pairwise comparisons with base predictions: {len(pair)}\n")
    if not group.empty:
        md.append("\n## Group Summary\n")
        md.append(group.to_markdown(index=False))
        md.append("\n")
    if not pair.empty:
        md.append("\n## Pairwise Details\n")
        md.append(pair.to_markdown(index=False))
        md.append("\n")
    (out_dir / "peft_softprompt_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[saved] {out_dir / 'peft_softprompt_metrics.csv'}")
    print(f"[saved] {out_dir / 'peft_softprompt_pairwise_gain.csv'}")
    print(f"[saved] {out_dir / 'peft_softprompt_group_summary.csv'}")
    print(f"[saved] {out_dir / 'peft_softprompt_report.md'}")


if __name__ == "__main__":
    main()
