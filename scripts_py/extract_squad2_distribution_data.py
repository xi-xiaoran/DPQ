#!/usr/bin/env python3
"""Extract SQuAD2 answerability confidence-distribution data from saved predictions.

This script does not run any model. It scans existing prediction JSONL files,
selects one canonical file per (model, method) under a source-priority policy,
and writes compact CSV files for downstream plotting.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_MODELS = ["qwen25_7b", "llama31_8b_instruct", "mistral7b_v03"]
DEFAULT_DATASET = "squad2_answerability"

MODEL_DISPLAY = {
    "qwen25_7b": "Qwen2.5-7B",
    "llama31_8b_instruct": "Llama-3.1-8B",
    "mistral7b_v03": "Mistral-7B-v0.3",
}

# A conservative source priority. Lower is preferred when duplicate (model, method_plot_id)
# files exist. Temperature-scaled rows are unique because the method id has *_tempscaled.
SOURCE_PRIORITY = {
    "formal_ablation": 10,
    "formal_core": 20,
    "dataselect": 30,
    "components": 35,
    "temperature_scaled": 40,
    "awq_oldcore": 50,
    "softprompt_zo": 60,
    "posthoc_or_other": 80,
    "other": 99,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."), help="Project root directory")
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"), help="Outputs directory relative to project root")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/final_distribution_analysis"), help="Output directory")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Dataset filename stem to scan")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model tags to include")
    parser.add_argument("--include-temperature-unscaled", action="store_true", help="Also include duplicate unscaled files from predictions_temperature_scaled")
    parser.add_argument("--include-smoke", action="store_true", help="Include smoke/debug prediction folders")
    parser.add_argument("--allow-empty", action="store_true", help="Do not fail if no files are found")
    return parser.parse_args()


@dataclass(frozen=True)
class CandidateFile:
    path: Path
    source_group: str
    source_priority: int
    setting: str
    model_tag: str
    method: str
    method_plot_id: str


def infer_source_group(path: Path) -> str:
    s = path.as_posix()
    if "/outputs/formal/predictions_ablation/" in s:
        return "formal_ablation"
    if "/outputs/formal/predictions_temperature_scaled/" in s:
        return "temperature_scaled"
    if "/outputs/formal/predictions/" in s:
        return "formal_core"
    if "/outputs/formal_ext_awq_oldcore/" in s:
        return "awq_oldcore"
    if "/outputs/formal_ext_softprompt_zo_final/" in s:
        return "softprompt_zo"
    if "/outputs/formal_ext_posthoc/" in s:
        return "posthoc_or_other"
    if "/outputs/formal_ext_dataselect/" in s:
        return "dataselect"
    if "/outputs/formal_ext_components/" in s:
        return "components"
    return "other"


def should_skip_path(path: Path, include_temperature_unscaled: bool, include_smoke: bool) -> bool:
    s = path.as_posix()
    if not include_smoke:
        # Do not skip on the substring "tmp" globally, otherwise every file
        # under a working directory is filtered out. Only skip actual debug/smoke
        # path components or names.
        parts = [part.lower() for part in path.parts]
        joined = "/".join(parts)
        if (
            any(part in {"smoke", "debug", "test_run", "tmp"} for part in parts)
            or any(part.endswith("_smoke") or part.startswith("smoke_") for part in parts)
            or "/predictions_llama_fp_smoke/" in joined
        ):
            return True
    # In the temperature-scaled folder, unscaled methods duplicate formal/core rows.
    if "/outputs/formal/predictions_temperature_scaled/" in s and not include_temperature_unscaled:
        method = path.parent.name
        if not method.endswith("_tempscaled"):
            return True
    return False


def first_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                return json.loads(line)
    raise ValueError(f"Empty JSONL file: {path}")


def sanitize_method_id(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.+-]+", "_", text.strip())
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unknown_method"


def infer_setting(path: Path, source_group: str) -> str:
    parts = path.parts
    if source_group == "softprompt_zo":
        # outputs/formal_ext_softprompt_zo_final/<setting>/predictions/<model>/<method>/squad2.jsonl
        try:
            idx = parts.index("formal_ext_softprompt_zo_final")
            return parts[idx + 1]
        except Exception:
            return "unknown_zo_setting"
    return "default"


def infer_method_plot_id(method: str, setting: str, source_group: str) -> str:
    method = sanitize_method_id(method)
    if source_group == "softprompt_zo":
        return sanitize_method_id(f"{method}__{setting}")
    return method


def collect_candidates(project_root: Path, outputs_root: Path, dataset: str, models: Sequence[str], include_temperature_unscaled: bool, include_smoke: bool) -> List[CandidateFile]:
    root = (project_root / outputs_root).resolve()
    pattern = f"**/{dataset}.jsonl"
    paths = sorted(root.glob(pattern))
    candidates: List[CandidateFile] = []
    model_set = set(models)
    for path in paths:
        if should_skip_path(path, include_temperature_unscaled, include_smoke):
            continue
        try:
            obj = first_json(path)
        except Exception:
            continue
        model_tag = str(obj.get("model_tag") or "")
        if model_tag not in model_set:
            continue
        method = str(obj.get("method") or path.parent.name)
        # Defensive check: a few old/debug files may have different dataset labels.
        if str(obj.get("dataset") or dataset) != dataset:
            continue
        source_group = infer_source_group(path)
        setting = infer_setting(path, source_group)
        method_plot_id = infer_method_plot_id(method, setting, source_group)
        candidates.append(
            CandidateFile(
                path=path,
                source_group=source_group,
                source_priority=SOURCE_PRIORITY.get(source_group, 99),
                setting=setting,
                model_tag=model_tag,
                method=method,
                method_plot_id=method_plot_id,
            )
        )
    return candidates


def select_canonical(candidates: Sequence[CandidateFile]) -> Tuple[List[CandidateFile], List[Dict[str, Any]]]:
    by_key: Dict[Tuple[str, str], List[CandidateFile]] = {}
    for c in candidates:
        by_key.setdefault((c.model_tag, c.method_plot_id), []).append(c)

    selected: List[CandidateFile] = []
    duplicate_rows: List[Dict[str, Any]] = []
    for key, files in sorted(by_key.items()):
        files_sorted = sorted(files, key=lambda c: (c.source_priority, len(c.path.as_posix()), c.path.as_posix()))
        keep = files_sorted[0]
        selected.append(keep)
        for dup in files_sorted[1:]:
            duplicate_rows.append(
                {
                    "model_tag": key[0],
                    "method_plot_id": key[1],
                    "kept_source_group": keep.source_group,
                    "kept_file": keep.path.as_posix(),
                    "dropped_source_group": dup.source_group,
                    "dropped_file": dup.path.as_posix(),
                }
            )
    return selected, duplicate_rows


def as_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return default


def as_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except Exception:
        return default


def parse_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value).strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n"}:
        return False
    return None


def iter_prediction_rows(cand: CandidateFile, project_root: Path) -> Iterable[Dict[str, Any]]:
    rel_path = cand.path.relative_to(project_root.resolve()).as_posix() if cand.path.is_absolute() else cand.path.as_posix()
    with cand.path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            probs = obj.get("probs") or obj.get("probabilities") or obj.get("option_probs")
            if not isinstance(probs, list) or len(probs) < 2:
                continue
            p_answerable = as_float(probs[0])
            p_unanswerable = as_float(probs[1])
            gold_idx = as_int(obj.get("gold_idx", obj.get("label", obj.get("answer_idx", -1))))
            pred_idx = as_int(obj.get("pred_idx", obj.get("prediction", -1)))
            correct_val = parse_bool(obj.get("correct"))
            if correct_val is None and gold_idx >= 0 and pred_idx >= 0:
                correct_val = pred_idx == gold_idx
            is_unknown_val = parse_bool(obj.get("is_unknown"))
            # Project convention: gold_idx=0 means answerable, gold_idx=1 means unanswerable.
            if gold_idx == 0:
                gold_answerable = True
            elif gold_idx == 1:
                gold_answerable = False
            elif is_unknown_val is not None:
                gold_answerable = not is_unknown_val
            else:
                gold_answerable = None
            confidence = as_float(obj.get("confidence", max(probs)))
            entropy = as_float(obj.get("entropy"))
            yield {
                "source_group": cand.source_group,
                "setting": cand.setting,
                "source_file": rel_path,
                "dataset": obj.get("dataset", DEFAULT_DATASET),
                "id": obj.get("id", f"row_{line_idx}"),
                "model_tag": cand.model_tag,
                "model_display": MODEL_DISPLAY.get(cand.model_tag, cand.model_tag),
                "method": cand.method,
                "method_plot_id": cand.method_plot_id,
                "load_mode": obj.get("load_mode", ""),
                "model_id": obj.get("model_id", ""),
                "gold_idx": gold_idx,
                "pred_idx": pred_idx,
                "correct": bool(correct_val) if correct_val is not None else None,
                "is_unknown": bool(is_unknown_val) if is_unknown_val is not None else None,
                "gold_answerable": bool(gold_answerable) if gold_answerable is not None else None,
                "p_answerable": p_answerable,
                "p_unanswerable": p_unanswerable,
                "confidence": confidence,
                "entropy": entropy,
            }


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    keys.append(k)
                    seen.add(k)
        fieldnames = keys
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def mean(values: Iterable[float]) -> float:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def make_coverage(rows: Sequence[Dict[str, Any]], models: Sequence[str]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((str(r["model_tag"]), str(r["method_plot_id"])), []).append(r)

    cov: List[Dict[str, Any]] = []
    for (model_tag, method_plot_id), group in sorted(grouped.items()):
        answerable = [r for r in group if r.get("gold_answerable") is True]
        unanswerable = [r for r in group if r.get("gold_answerable") is False]
        correct = [r for r in group if r.get("correct") is True]
        wrong = [r for r in group if r.get("correct") is False]
        cov.append(
            {
                "model_tag": model_tag,
                "model_display": MODEL_DISPLAY.get(model_tag, model_tag),
                "method_plot_id": method_plot_id,
                "method": group[0].get("method", method_plot_id),
                "source_group": group[0].get("source_group", ""),
                "setting": group[0].get("setting", ""),
                "n": len(group),
                "n_answerable": len(answerable),
                "n_unanswerable": len(unanswerable),
                "n_correct": len(correct),
                "n_wrong": len(wrong),
                "accuracy": mean(float(bool(r.get("correct"))) for r in group if r.get("correct") is not None),
                "mean_p_answerable_on_answerable": mean(as_float(r.get("p_answerable")) for r in answerable),
                "mean_p_answerable_on_unanswerable": mean(as_float(r.get("p_answerable")) for r in unanswerable),
                "mean_confidence_on_correct": mean(as_float(r.get("confidence")) for r in correct),
                "mean_confidence_on_wrong": mean(as_float(r.get("confidence")) for r in wrong),
                "source_file": group[0].get("source_file", ""),
            }
        )

    # Add method-level completeness information.
    by_method: Dict[str, List[Dict[str, Any]]] = {}
    for row in cov:
        by_method.setdefault(str(row["method_plot_id"]), []).append(row)
    complete_methods = {
        m: sorted({r["model_tag"] for r in rs}) == sorted(models)
        for m, rs in by_method.items()
    }
    for row in cov:
        row["complete_three_models"] = complete_methods[str(row["method_plot_id"])]
    return cov


def write_readme(out_dir: Path, args: argparse.Namespace, rows: Sequence[Dict[str, Any]], coverage: Sequence[Dict[str, Any]], duplicate_rows: Sequence[Dict[str, Any]]) -> None:
    num_methods = len({r["method_plot_id"] for r in rows})
    complete_methods = sorted({r["method_plot_id"] for r in coverage if str(r.get("complete_three_models")) == "True" or r.get("complete_three_models") is True})
    text = f"""# SQuAD2 Distribution Analysis Data

This directory contains compact distribution data extracted from existing prediction JSONL files. No models were rerun.

## Files

- `squad2_distribution_data.csv`: one row per prediction example after canonical source selection.
- `squad2_distribution_coverage.csv`: one row per model/method with counts and simple diagnostics.
- `squad2_distribution_duplicates.csv`: duplicate prediction files that were dropped by the source-priority policy.
- `squad2_distribution_selected_files.csv`: canonical prediction files used for extraction.

## Extraction scope

- Dataset: `{args.dataset}`
- Models: `{', '.join(args.models)}`
- Extracted rows: `{len(rows)}`
- Extracted method ids: `{num_methods}`
- Complete method ids across all selected models: `{len(complete_methods)}`
- Dropped duplicate files: `{len(duplicate_rows)}`

## Key columns

- `p_answerable`: probability assigned to the answerable option (`probs[0]`).
- `gold_answerable`: true for answerable examples, false for unanswerable examples.
- `confidence`: max option probability.
- `correct`: whether the predicted option matches the gold option.
- `method_plot_id`: method id used for plotting; ZO soft-prompt methods include the hyperparameter setting.
- `source_group`: canonical source group selected for the method.

Use `p_answerable` for answerable/unanswerable distribution plots, and use `confidence` for correct/wrong distribution plots.
"""
    (out_dir / "README_EXTRACTED_DATA.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    out_dir = (project_root / args.out_dir).resolve() if not args.out_dir.is_absolute() else args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = collect_candidates(
        project_root=project_root,
        outputs_root=args.outputs_root,
        dataset=args.dataset,
        models=args.models,
        include_temperature_unscaled=args.include_temperature_unscaled,
        include_smoke=args.include_smoke,
    )
    selected, duplicate_rows = select_canonical(candidates)
    if not selected and not args.allow_empty:
        raise SystemExit("No canonical prediction files found. Check --project-root, --outputs-root, and --models.")

    rows: List[Dict[str, Any]] = []
    selected_rows: List[Dict[str, Any]] = []
    for cand in selected:
        selected_rows.append(
            {
                "model_tag": cand.model_tag,
                "method": cand.method,
                "method_plot_id": cand.method_plot_id,
                "source_group": cand.source_group,
                "setting": cand.setting,
                "source_priority": cand.source_priority,
                "source_file": cand.path.relative_to(project_root).as_posix() if cand.path.is_absolute() else cand.path.as_posix(),
            }
        )
        rows.extend(iter_prediction_rows(cand, project_root=project_root))

    coverage = make_coverage(rows, args.models)

    write_csv(out_dir / "squad2_distribution_data.csv", rows)
    write_csv(out_dir / "squad2_distribution_coverage.csv", coverage)
    write_csv(out_dir / "squad2_distribution_duplicates.csv", duplicate_rows)
    write_csv(out_dir / "squad2_distribution_selected_files.csv", selected_rows)
    write_readme(out_dir, args, rows, coverage, duplicate_rows)

    print(json.dumps({
        "event": "squad2_distribution_extract_done",
        "out_dir": out_dir.as_posix(),
        "candidate_files": len(candidates),
        "selected_files": len(selected),
        "dropped_duplicates": len(duplicate_rows),
        "rows": len(rows),
        "methods": len({r["method_plot_id"] for r in rows}),
        "coverage_csv": (out_dir / "squad2_distribution_coverage.csv").as_posix(),
        "data_csv": (out_dir / "squad2_distribution_data.csv").as_posix(),
    }, indent=2))


if __name__ == "__main__":
    main()
