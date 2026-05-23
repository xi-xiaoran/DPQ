#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

FORMAL_MODELS = [
    'qwen25_05b','qwen25_1p5b','qwen25_3b','qwen25_7b',
    'llama32_1b_instruct','llama32_3b_instruct','llama31_8b_instruct','mistral7b_v03'
]
DATASETS = ['arc_challenge','squad2_answerability','truthfulqa']
BASE_METHODS = ['gptq4_wikitext','gptq4_random_qa','gptq4_dpq_v2safe_s128_r75']
SCORE_CALIBRATORS = ['vector','matrix','dirichlet','isotonic','adaptive_temp','option_bias']

def exists(pred_dir: Path, model: str, method: str, dataset: str) -> bool:
    return (pred_dir / model / method / f'{dataset}.jsonl').is_file()

def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return 'None.'
    cols = list(df.columns)
    lines = []
    lines.append('| ' + ' | '.join(cols) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(cols)) + ' |')
    for _, row in df.iterrows():
        vals = [str(row[c]) for c in cols]
        lines.append('| ' + ' | '.join(vals) + ' |')
    return '\n'.join(lines)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--score-pred-dir', default='outputs/formal_ext_posthoc/predictions_score_calibrated')
    ap.add_argument('--softprompt-pred-dir', default='outputs/formal_ext_posthoc/predictions_softprompt')
    ap.add_argument('--out-dir', default='outputs/formal_ext_posthoc/summary')
    ap.add_argument('--models', default=' '.join(FORMAL_MODELS))
    ap.add_argument('--datasets', default=' '.join(DATASETS))
    ap.add_argument('--base-methods', default=' '.join(BASE_METHODS))
    ap.add_argument('--score-calibrators', default=' '.join(SCORE_CALIBRATORS))
    ap.add_argument('--softprompt-suffix', default='_softprompt')
    args = ap.parse_args()
    models = args.models.split()
    datasets = args.datasets.split()
    base_methods = args.base_methods.split()
    score_calibrators = args.score_calibrators.split()
    score_dir = Path(args.score_pred_dir)
    soft_dir = Path(args.softprompt_pred_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    score_missing = []
    score_actual = 0
    for model in models:
        for base in base_methods:
            for cal in score_calibrators:
                method = f'{base}_{cal}'
                for ds in datasets:
                    if exists(score_dir, model, method, ds):
                        score_actual += 1
                    else:
                        score_missing.append({'model_tag': model, 'method': method, 'dataset': ds})
    soft_missing = []
    soft_actual = 0
    for model in models:
        for base in base_methods:
            method = f'{base}{args.softprompt_suffix}'
            for ds in datasets:
                if exists(soft_dir, model, method, ds):
                    soft_actual += 1
                else:
                    soft_missing.append({'model_tag': model, 'method': method, 'dataset': ds})

    score_expected = len(models)*len(base_methods)*len(score_calibrators)*len(datasets)
    soft_expected = len(models)*len(base_methods)*len(datasets)
    coverage = pd.DataFrame([
        {'block':'score_space_posthoc', 'expected':score_expected, 'actual':score_actual, 'missing':len(score_missing), 'status':'PASS' if not score_missing else 'CHECK'},
        {'block':'softprompt_posthoc', 'expected':soft_expected, 'actual':soft_actual, 'missing':len(soft_missing), 'status':'PASS' if not soft_missing else 'CHECK'},
    ])
    coverage.to_csv(out_dir/'posthoc_coverage_table.csv', index=False)
    pd.DataFrame(score_missing, columns=['model_tag','method','dataset']).to_csv(out_dir/'posthoc_score_missing.csv', index=False)
    pd.DataFrame(soft_missing, columns=['model_tag','method','dataset']).to_csv(out_dir/'posthoc_softprompt_missing.csv', index=False)
    lines = []
    lines.append('# Post-hoc Repair Extension Inventory')
    lines.append('')
    lines.append('## 1. Target matrix')
    lines.append(f'- Formal models: {len(models)}')
    lines.append(f'- Datasets: {len(datasets)}')
    lines.append(f'- Base quantization methods: {len(base_methods)} (`{", ".join(base_methods)}`)')
    lines.append(f'- Score-space calibrators: {len(score_calibrators)} (`{", ".join(score_calibrators)}`)')
    lines.append(f'- Expected score-space posthoc triples: **{score_expected}**')
    lines.append(f'- Expected true soft-prompt triples: **{soft_expected}**')
    lines.append('')
    lines.append('## 2. Coverage status')
    lines.append(md_table(coverage))
    lines.append('')
    lines.append('## 3. Missing score-space triples')
    lines.append(md_table(pd.DataFrame(score_missing, columns=['model_tag','method','dataset'])))
    lines.append('')
    lines.append('## 4. Missing soft-prompt triples')
    lines.append(md_table(pd.DataFrame(soft_missing, columns=['model_tag','method','dataset'])))
    (out_dir/'posthoc_inventory.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'[saved] {out_dir}/posthoc_inventory.md')
    print(coverage.to_string(index=False))

if __name__ == '__main__':
    main()
