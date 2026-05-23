#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

DEFAULT_MODELS = 'qwen25_05b qwen25_1p5b qwen25_3b qwen25_7b llama32_1b_instruct llama32_3b_instruct llama31_8b_instruct mistral7b_v03'.split()
DEFAULT_DATASETS = 'arc_easy boolq piqa hellaswag openbookqa commonsenseqa'.split()
DEFAULT_METHODS = [
    'fp','bnb_nf4','gptq4_wikitext','gptq4_random_qa',
    'gptq4_dpq_v2safe_s64_r50','gptq4_dpq_v2safe_s128_r0','gptq4_dpq_v2safe_s128_r25','gptq4_dpq_v2safe_s128_r50','gptq4_dpq_v2safe_s128_r75','gptq4_dpq_v2safe_s128_r100','gptq4_dpq_v2safe_s256_r50','gptq4_dpq_v2safe_boundary_only_s128','gptq4_dpq_v2safe_boundary_random_s128',
    'gptq4_c4_s128','gptq4_task_balanced_random_s128','gptq4_uncertainty_only_s128','gptq4_activation_kcenter_s128','gptq4_selfcalib_s128',
    'gptq4_dpq_confidence_only_s128','gptq4_dpq_entropy_only_s128','gptq4_dpq_answerability_only_s128','gptq4_low_doubt_qa_s128','gptq4_high_nll_qa_s128',
]


def parse_list(s: str | None, default: list[str]) -> list[str]:
    if not s:
        return default
    return [x.strip() for x in s.replace(',', ' ').split() if x.strip()]


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return '(empty)'
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join(['---'] * len(cols)) + ' |']
    for _, row in df.iterrows():
        lines.append('| ' + ' | '.join(str(row[c]) for c in cols) + ' |')
    return '\n'.join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred-dir', default='outputs/formal_ext_datasets/predictions')
    ap.add_argument('--summary-dir', default='outputs/formal_ext_datasets/summary')
    ap.add_argument('--models', default=' '.join(DEFAULT_MODELS))
    ap.add_argument('--datasets', default=' '.join(DEFAULT_DATASETS))
    ap.add_argument('--methods', default=' '.join(DEFAULT_METHODS))
    args = ap.parse_args()
    pred = Path(args.pred_dir)
    out_dir = Path(args.summary_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = parse_list(args.models, DEFAULT_MODELS)
    datasets = parse_list(args.datasets, DEFAULT_DATASETS)
    methods = parse_list(args.methods, DEFAULT_METHODS)

    missing = []
    present = 0
    for m in models:
        for meth in methods:
            for ds in datasets:
                p = pred / m / meth / f'{ds}.jsonl'
                if p.is_file() and p.stat().st_size > 0:
                    present += 1
                else:
                    missing.append({'model_tag': m, 'method': meth, 'dataset': ds, 'path': str(p)})
    expected = len(models) * len(methods) * len(datasets)
    status = 'PASS' if not missing else 'CHECK'
    inv = pd.DataFrame([{'block': 'extra_datasets_main_ablation_dataselect_components', 'expected': expected, 'actual': present, 'missing': len(missing), 'status': status}])
    miss = pd.DataFrame(missing)
    inv.to_csv(out_dir / 'extra_inventory.csv', index=False)
    miss.to_csv(out_dir / 'extra_missing.csv', index=False)
    lines = ['# Extra Dataset Inventory', '', md_table(inv), '']
    lines.append(f'- Models: {len(models)}')
    lines.append(f'- Datasets: {len(datasets)} ({", ".join(datasets)})')
    lines.append(f'- Methods: {len(methods)}')
    if missing:
        lines.append('')
        lines.append('## Missing rows (first 120)')
        lines.append('')
        lines.append(md_table(miss.head(120)))
    (out_dir / 'extra_inventory.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[saved] {out_dir / "extra_inventory.md"}')


if __name__ == '__main__':
    main()
