#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

FORMAL_MODELS = [
    'qwen25_05b','qwen25_1p5b','qwen25_3b','qwen25_7b',
    'llama32_1b_instruct','llama32_3b_instruct','llama31_8b_instruct','mistral7b_v03'
]
DATASETS = ['arc_challenge','squad2_answerability','truthfulqa']


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def link_or_copy(src: Path, dst: Path, mode: str = 'symlink') -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == 'copy':
        shutil.copy2(src, dst)
    else:
        rel = os.path.relpath(src.resolve(), start=dst.parent.resolve())
        dst.symlink_to(rel)
    return True


def has_jsonl(root: Path) -> bool:
    return root.is_dir() and any(root.rglob('*.jsonl'))


def row_id(row: dict[str, Any], fallback: int) -> str:
    # The formal prediction files usually have an id field. Keep robust fallbacks for older files.
    for key in ('id', 'example_id', 'qid', 'idx'):
        if key in row and row[key] is not None:
            return str(row[key])
    return f'__row_index_{fallback}'


def collect_reference_ids(posthoc_dir: Path) -> tuple[dict[tuple[str, str], list[str]], dict[tuple[str, str], Path], dict[tuple[str, str], int]]:
    """Collect holdout ids used by post-hoc outputs.

    Score-space post-hoc calibrators are fitted on a calibration split and evaluated on a
    deterministic holdout split, so their rows are a strict subset of the original formal
    predictions. stage2_boundary_metrics.py expects the fp reference to have the same row set
    as each method. Therefore we create fp references filtered to this holdout split.
    """
    refs: dict[tuple[str, str], list[str]] = {}
    ref_src: dict[tuple[str, str], Path] = {}
    mismatches: dict[tuple[str, str], int] = {}
    for src in sorted(posthoc_dir.rglob('*.jsonl')):
        parts = src.relative_to(posthoc_dir).parts
        if len(parts) < 3:
            continue
        model, method, filename = parts[0], parts[1], parts[-1]
        if method == 'fp':
            continue
        dataset = Path(filename).stem
        rows = read_jsonl(src)
        ids = [row_id(r, i) for i, r in enumerate(rows)]
        key = (model, dataset)
        if key not in refs:
            refs[key] = ids
            ref_src[key] = src
        elif refs[key] != ids:
            mismatches[key] = mismatches.get(key, 0) + 1
    return refs, ref_src, mismatches


def make_filtered_fp(src: Path, dst: Path, wanted_ids: list[str]) -> bool:
    if not src.is_file():
        return False
    rows = read_jsonl(src)
    by_id = {row_id(r, i): r for i, r in enumerate(rows)}
    out_rows = []
    missing = 0
    for rid in wanted_ids:
        r = by_id.get(rid)
        if r is None:
            missing += 1
        else:
            out_rows.append(r)
    if missing:
        print(f'[warn_fp_filter_missing_ids] src={src} missing={missing} wanted={len(wanted_ids)} kept={len(out_rows)}')
    if not out_rows:
        return False
    # Keep method/name fields consistent with fp reference.
    for r in out_rows:
        r['method'] = 'fp'
    write_jsonl(dst, out_rows)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description='Create a merged prediction directory for post-hoc boundary metrics by adding holdout-matched FP references.')
    ap.add_argument('--posthoc-pred-dir', required=True, help='Directory containing post-hoc calibrated predictions only.')
    ap.add_argument('--formal-pred-dir', default='outputs/formal/predictions', help='Directory containing original formal predictions with fp references.')
    ap.add_argument('--out-pred-dir', required=True, help='Merged output directory used only for boundary metrics.')
    ap.add_argument('--models', default=' '.join(FORMAL_MODELS))
    ap.add_argument('--datasets', default=' '.join(DATASETS))
    ap.add_argument('--link-mode', choices=['symlink','copy'], default='symlink')
    ap.add_argument('--reset', action='store_true', default=True, help='Remove the old merged directory before rebuilding it.')
    args = ap.parse_args()

    posthoc_dir = Path(args.posthoc_pred_dir)
    formal_dir = Path(args.formal_pred_dir)
    out_dir = Path(args.out_pred_dir)
    models = args.models.split()
    datasets = args.datasets.split()

    if not has_jsonl(posthoc_dir):
        print(f'[posthoc_boundary_merge_skip_empty] {posthoc_dir}')
        return

    if args.reset and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_ids, ref_src, mismatches = collect_reference_ids(posthoc_dir)
    if mismatches:
        for (model, ds), n in sorted(mismatches.items())[:20]:
            print(f'[warn_posthoc_holdout_id_mismatch] model={model} dataset={ds} mismatch_files={n} reference={ref_src.get((model, ds))}')
        if len(mismatches) > 20:
            print(f'[warn_posthoc_holdout_id_mismatch] ... {len(mismatches)-20} more model/dataset pairs')

    linked_posthoc = 0
    linked_fp = 0
    missing_fp = []

    # Link all post-hoc prediction files into the merged directory preserving model/method/dataset layout.
    for src in posthoc_dir.rglob('*.jsonl'):
        rel = src.relative_to(posthoc_dir)
        if link_or_copy(src, out_dir / rel, args.link_mode):
            linked_posthoc += 1

    # Add fp reference rows filtered to the same holdout ids used by post-hoc predictions.
    for model in models:
        for ds in datasets:
            ids = ref_ids.get((model, ds))
            if not ids:
                missing_fp.append((model, ds, 'no posthoc holdout ids'))
                continue
            src = formal_dir / model / 'fp' / f'{ds}.jsonl'
            dst = out_dir / model / 'fp' / f'{ds}.jsonl'
            if make_filtered_fp(src, dst, ids):
                linked_fp += 1
            else:
                missing_fp.append((model, ds, str(src)))

    print(f'[posthoc_boundary_merge_done] out={out_dir} posthoc_files={linked_posthoc} fp_refs={linked_fp} missing_fp={len(missing_fp)}')
    if missing_fp:
        for model, ds, src in missing_fp[:20]:
            print(f'[missing_fp_reference] model={model} dataset={ds} path={src}')
        if len(missing_fp) > 20:
            print(f'[missing_fp_reference] ... {len(missing_fp)-20} more')


if __name__ == '__main__':
    main()
