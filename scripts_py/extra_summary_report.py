#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import math


def fmt(x):
    if pd.isna(x): return ''
    if isinstance(x, float): return f'{x:.4f}' if math.isfinite(x) else ''
    return str(x)

def md_table(df: pd.DataFrame, cols=None, max_rows=80) -> str:
    if df.empty:
        return '(empty)'
    if cols is None:
        cols = list(df.columns)
    cols = [c for c in cols if c in df.columns]
    dd = df.head(max_rows)
    lines = ['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join(['---'] * len(cols)) + ' |']
    for _, r in dd.iterrows():
        lines.append('| ' + ' | '.join(fmt(r[c]) for c in cols) + ' |')
    if len(df) > max_rows:
        lines.append(f'\n... showing {max_rows} of {len(df)} rows ...')
    return '\n'.join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics-csv', default='outputs/formal_ext_datasets/summary/extra_metrics.csv')
    ap.add_argument('--boundary-csv', default='outputs/formal_ext_datasets/summary/extra_boundary_metrics.csv')
    ap.add_argument('--inventory-md', default='outputs/formal_ext_datasets/summary/extra_inventory.md')
    ap.add_argument('--out-md', default='outputs/formal_ext_datasets/summary/extra_report.md')
    args = ap.parse_args()
    metrics = pd.read_csv(args.metrics_csv) if Path(args.metrics_csv).exists() else pd.DataFrame()
    boundary = pd.read_csv(args.boundary_csv) if Path(args.boundary_csv).exists() else pd.DataFrame()
    out = Path(args.out_md); out.parent.mkdir(parents=True, exist_ok=True)
    lines = ['# Extra Dataset Extension Report', '']
    lines.append(f'- Metrics rows: {len(metrics)}')
    lines.append(f'- Boundary rows: {len(boundary)}')
    lines.append('')
    if Path(args.inventory_md).exists():
        lines.append('## Inventory')
        lines.append('')
        lines.append(Path(args.inventory_md).read_text(encoding='utf-8'))
        lines.append('')
    if not metrics.empty:
        fam = metrics.copy()
        fam['family'] = fam['method'].map(lambda m: 'fp' if m=='fp' else ('bnb' if m=='bnb_nf4' else ('dpq' if 'dpq' in m else ('dataselect' if any(x in m for x in ['c4','task_balanced','uncertainty_only','activation_kcenter','selfcalib']) else 'other'))))
        agg = fam.groupby(['dataset','family'], as_index=False).agg(mean_accuracy=('accuracy','mean'), mean_ece=('ece','mean'), mean_nll=('nll','mean'), n=('accuracy','count'))
        lines.append('## Dataset × family aggregate')
        lines.append('')
        lines.append(md_table(agg, ['dataset','family','n','mean_accuracy','mean_ece','mean_nll'], max_rows=120))
        lines.append('')
        key_methods = ['fp','bnb_nf4','gptq4_random_qa','gptq4_wikitext','gptq4_dpq_v2safe_s128_r75','gptq4_uncertainty_only_s128','gptq4_activation_kcenter_s128','gptq4_dpq_answerability_only_s128']
        sub = metrics[metrics['method'].isin(key_methods)].copy()
        lines.append('## Key methods (first rows)')
        lines.append('')
        lines.append(md_table(sub.sort_values(['dataset','model_tag','method']), ['model_tag','dataset','method','n','accuracy','ece','adaptive_ece','nll','brier','error_auroc','aurc','jsd_to_fp'], max_rows=160))
        lines.append('')
    if not boundary.empty:
        b = boundary.copy()
        key_methods = ['bnb_nf4','gptq4_random_qa','gptq4_wikitext','gptq4_dpq_v2safe_s128_r75','gptq4_uncertainty_only_s128','gptq4_activation_kcenter_s128','gptq4_dpq_answerability_only_s128']
        subb = b[b['method'].isin(key_methods)].copy()
        lines.append('## FP-preservation boundary metrics for key methods')
        lines.append('')
        lines.append(md_table(subb.sort_values(['dataset','model_tag','method']), ['model_tag','dataset','method','n','method_accuracy','prediction_agreement_with_fp','mean_jsd_to_fp','mean_abs_margin_delta','margin_corr_with_fp'], max_rows=160))
        lines.append('')
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[saved] {out}')

if __name__ == '__main__':
    main()
