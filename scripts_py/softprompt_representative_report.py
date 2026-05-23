#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dpq.io import read_jsonl, ensure_dir
from dpq.metrics import expected_calibration_error, adaptive_ece, brier_score, nll_score, js_divergence


def row_id(row: dict[str, Any], fallback: int) -> str:
    for k in ('id', 'example_id', 'qid', 'idx'):
        if row.get(k) is not None:
            return str(row[k])
    return f'__idx_{fallback}'


def margin(probs: list[float]) -> float:
    vals = sorted([float(x) for x in probs], reverse=True)
    if len(vals) < 2:
        return float('nan')
    return vals[0] - vals[1]


def pearson(x: list[float], y: list[float]) -> float:
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 3 or float(np.std(a)) == 0 or float(np.std(b)) == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def pred_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row_id(r, i): r for i, r in enumerate(rows)}


def method_metrics(rows: list[dict[str, Any]], fp_rows: list[dict[str, Any]] | None = None, dataset: str | None = None) -> dict[str, Any]:
    if not rows:
        return {}
    corr = np.asarray([1.0 if r.get('correct') else 0.0 for r in rows])
    conf = np.asarray([float(r.get('confidence', np.nan)) for r in rows])
    probs = [r.get('probs') or [] for r in rows]
    gold = [int(r.get('gold_idx', -1)) for r in rows]
    out: dict[str, Any] = {
        'n': len(rows),
        'accuracy': float(np.mean(corr)),
        'ece': expected_calibration_error(conf, corr),
        'adaptive_ece': adaptive_ece(conf, corr),
        'nll': nll_score(probs, gold),
        'brier': brier_score(probs, gold),
        'mean_confidence': float(np.nanmean(conf)),
        'mean_margin': float(np.nanmean([margin(p) for p in probs])),
    }
    if fp_rows is not None and len(fp_rows) == len(rows) and rows:
        fp_pred = np.asarray([int(r.get('pred_idx', -1)) for r in fp_rows])
        pr_pred = np.asarray([int(r.get('pred_idx', -1)) for r in rows])
        fp_corr = np.asarray([1.0 if r.get('correct') else 0.0 for r in fp_rows])
        pr_corr = corr
        fp_conf = np.asarray([float(r.get('confidence', np.nan)) for r in fp_rows])
        pr_conf = conf
        fp_marg = [margin(r.get('probs') or []) for r in fp_rows]
        pr_marg = [margin(r.get('probs') or []) for r in rows]
        jsds = [js_divergence(fr.get('probs') or [], rr.get('probs') or []) for fr, rr in zip(fp_rows, rows)]
        out.update({
            'fp_accuracy': float(np.mean(fp_corr)),
            'accuracy_delta_vs_fp': float(np.mean(pr_corr) - np.mean(fp_corr)),
            'prediction_agreement_with_fp': float(np.mean(fp_pred == pr_pred)),
            'correctness_agreement_with_fp': float(np.mean(fp_corr == pr_corr)),
            'mean_jsd_to_fp': float(np.nanmean(jsds)),
            'mean_abs_confidence_delta': float(np.nanmean(np.abs(pr_conf - fp_conf))),
            'mean_confidence_delta': float(np.nanmean(pr_conf - fp_conf)),
            'mean_abs_margin_delta': float(np.nanmean(np.abs(np.asarray(pr_marg) - np.asarray(fp_marg)))),
            'margin_corr_with_fp': pearson(fp_marg, pr_marg),
        })
        labs = sorted(set(fp_pred.tolist()) | set(pr_pred.tolist()))
        out['pred_distribution_l1_vs_fp'] = sum(abs(float(np.mean(fp_pred == lab)) - float(np.mean(pr_pred == lab))) for lab in labs)
        if dataset == 'squad2_answerability':
            is_unknown = np.asarray([bool(r.get('is_unknown')) for r in rows])
            is_ans = ~is_unknown
            out['fp_pred_A_rate'] = float(np.mean(fp_pred == 0))
            out['method_pred_A_rate'] = float(np.mean(pr_pred == 0))
            out['pred_A_rate_delta_vs_fp'] = out['method_pred_A_rate'] - out['fp_pred_A_rate']
            if np.any(is_ans):
                out['fp_answerable_acc'] = float(np.mean(fp_corr[is_ans]))
                out['method_answerable_acc'] = float(np.mean(pr_corr[is_ans]))
                out['answerable_acc_delta_vs_fp'] = out['method_answerable_acc'] - out['fp_answerable_acc']
                out['answerable_false_unanswerable_rate'] = float(np.mean(pr_pred[is_ans] == 1))
            if np.any(is_unknown):
                out['fp_unanswerable_acc'] = float(np.mean(fp_corr[is_unknown]))
                out['method_unanswerable_acc'] = float(np.mean(pr_corr[is_unknown]))
                out['unanswerable_acc_delta_vs_fp'] = out['method_unanswerable_acc'] - out['fp_unanswerable_acc']
                out['unknown_false_answer_rate'] = float(np.mean(pr_pred[is_unknown] == 0))
            if 'fp_answerable_acc' in out and 'fp_unanswerable_acc' in out:
                out['boundary_acc_deviation_from_fp'] = abs(out['method_answerable_acc'] - out['fp_answerable_acc']) + abs(out['method_unanswerable_acc'] - out['fp_unanswerable_acc'])
                out['boundary_rate_deviation_from_fp'] = abs(out['method_pred_A_rate'] - out['fp_pred_A_rate'])
    return out


def load_rows_for_ids(path: Path, ids: list[str]) -> list[dict[str, Any]] | None:
    if not path.is_file():
        return None
    mp = pred_map(read_jsonl(path))
    rows = [mp.get(rid) for rid in ids]
    if not all(r is not None for r in rows):
        return None
    return [r for r in rows if r is not None]


def find_pred_file(pred_dirs: list[Path], model: str, method: str, dataset: str) -> Path | None:
    for d in pred_dirs:
        p = d / model / method / f'{dataset}.jsonl'
        if p.is_file():
            return p
    return None


def fmt(x: Any) -> str:
    if pd.isna(x):
        return ''
    if isinstance(x, float):
        return f'{x:.4f}' if math.isfinite(x) else ''
    return str(x)


def md_table(df: pd.DataFrame, cols: list[str], max_rows: int | None = None) -> str:
    cols = [c for c in cols if c in df.columns]
    if df.empty or not cols:
        return '(empty)'
    dd = df if max_rows is None else df.head(max_rows)
    lines = ['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join(['---'] * len(cols)) + ' |']
    for _, row in dd[cols].iterrows():
        lines.append('| ' + ' | '.join(fmt(row[c]) for c in cols) + ' |')
    if max_rows is not None and len(df) > max_rows:
        lines.append(f'\n... showing {max_rows} of {len(df)} rows ...')
    return '\n'.join(lines)


def add_prefixed(out: dict[str, Any], prefix: str, metrics: dict[str, Any]) -> None:
    for k, v in metrics.items():
        out[f'{prefix}_{k}'] = v


def main() -> None:
    ap = argparse.ArgumentParser(description='Summarize representative soft-prompt post-calibration experiments.')
    ap.add_argument('--softprompt-pred-dir', default='outputs/formal_ext_softprompt/predictions')
    ap.add_argument('--base-pred-dirs', nargs='+', default=['outputs/formal/predictions', 'outputs/formal_ext_datasets/predictions'])
    ap.add_argument('--out-dir', default='outputs/formal_ext_softprompt/summary')
    args = ap.parse_args()

    soft_dir = Path(args.softprompt_pred_dir)
    base_dirs = [Path(p) for p in args.base_pred_dirs]
    out_dir = ensure_dir(args.out_dir)

    rows_pair: list[dict[str, Any]] = []
    missing: list[str] = []
    for p in sorted(soft_dir.glob('*/*/*.jsonl')):
        model = p.parts[-3]
        soft_method = p.parts[-2]
        dataset = p.stem
        soft_rows = read_jsonl(p)
        if not soft_rows:
            continue
        base_method = str(soft_rows[0].get('posthoc_base_method') or soft_method.replace('_softprompt', ''))
        ids = [row_id(r, i) for i, r in enumerate(soft_rows)]
        base_path = find_pred_file(base_dirs, model, base_method, dataset)
        fp_path = find_pred_file(base_dirs, model, 'fp', dataset)
        if base_path is None:
            missing.append(f'missing base {model}/{base_method}/{dataset}')
            continue
        if fp_path is None:
            missing.append(f'missing fp {model}/{dataset}')
            continue
        base_rows = load_rows_for_ids(base_path, ids)
        fp_rows = load_rows_for_ids(fp_path, ids)
        if base_rows is None or fp_rows is None:
            missing.append(f'id mismatch {model}/{base_method}/{dataset}')
            continue
        bm = method_metrics(base_rows, fp_rows, dataset)
        sm = method_metrics(soft_rows, fp_rows, dataset)
        out: dict[str, Any] = {
            'model_tag': model,
            'dataset': dataset,
            'base_method': base_method,
            'softprompt_method': soft_method,
            'n': len(soft_rows),
        }
        add_prefixed(out, 'base', bm)
        add_prefixed(out, 'softprompt', sm)
        # Positive values below mean soft-prompt improves the target metric.
        for metric, direction in [
            ('accuracy', 'higher'),
            ('prediction_agreement_with_fp', 'higher'),
            ('ece', 'lower'),
            ('adaptive_ece', 'lower'),
            ('nll', 'lower'),
            ('brier', 'lower'),
            ('mean_jsd_to_fp', 'lower'),
            ('mean_abs_margin_delta', 'lower'),
            ('mean_abs_confidence_delta', 'lower'),
            ('boundary_acc_deviation_from_fp', 'lower'),
            ('boundary_rate_deviation_from_fp', 'lower'),
            ('unknown_false_answer_rate', 'lower'),
        ]:
            b = bm.get(metric, float('nan'))
            s = sm.get(metric, float('nan'))
            if direction == 'higher':
                out[f'{metric}_improvement'] = float(s - b) if pd.notna(b) and pd.notna(s) else float('nan')
            else:
                out[f'{metric}_improvement'] = float(b - s) if pd.notna(b) and pd.notna(s) else float('nan')
        rows_pair.append(out)

    df = pd.DataFrame(rows_pair)
    df.to_csv(out_dir / 'softprompt_pairwise_gain.csv', index=False)
    pd.DataFrame({'warning': missing}).to_csv(out_dir / 'softprompt_missing_or_mismatch.csv', index=False)

    if not df.empty:
        group = df.groupby(['base_method', 'dataset'], dropna=False).agg(
            n_settings=('n', 'count'),
            mean_base_acc=('base_accuracy', 'mean'),
            mean_soft_acc=('softprompt_accuracy', 'mean'),
            mean_acc_improvement=('accuracy_improvement', 'mean'),
            mean_base_ece=('base_ece', 'mean'),
            mean_soft_ece=('softprompt_ece', 'mean'),
            mean_ece_improvement=('ece_improvement', 'mean'),
            mean_base_fp_agreement=('base_prediction_agreement_with_fp', 'mean'),
            mean_soft_fp_agreement=('softprompt_prediction_agreement_with_fp', 'mean'),
            mean_fp_agreement_improvement=('prediction_agreement_with_fp_improvement', 'mean'),
            mean_jsd_improvement=('mean_jsd_to_fp_improvement', 'mean'),
            mean_margin_delta_improvement=('mean_abs_margin_delta_improvement', 'mean'),
            mean_boundary_acc_dev_improvement=('boundary_acc_deviation_from_fp_improvement', 'mean'),
            mean_boundary_rate_dev_improvement=('boundary_rate_deviation_from_fp_improvement', 'mean'),
        ).reset_index()
        group.to_csv(out_dir / 'softprompt_group_summary.csv', index=False)
    else:
        group = pd.DataFrame()
        group.to_csv(out_dir / 'softprompt_group_summary.csv', index=False)

    lines: list[str] = []
    lines.append('# Representative Soft-Prompt Post-Calibration Report')
    lines.append('')
    lines.append('This report compares each quantized base method against the same model plus a trained soft prompt on the held-out split used by the soft-prompt routine. Positive improvement values mean the soft prompt improves the corresponding objective: higher accuracy/FP agreement, or lower ECE/NLL/Brier/JSD/margin/boundary deviation.')
    lines.append('')
    lines.append('## Coverage')
    lines.append(f'- Soft-prompt rows summarized: {len(df)}')
    lines.append(f'- Missing/mismatch warnings: {len(missing)}')
    if missing:
        lines.append('')
        lines.append('### Warnings')
        for w in missing[:50]:
            lines.append(f'- {w}')
    lines.append('')
    lines.append('## Group summary')
    group_cols = ['base_method','dataset','n_settings','mean_base_acc','mean_soft_acc','mean_acc_improvement','mean_base_ece','mean_soft_ece','mean_ece_improvement','mean_base_fp_agreement','mean_soft_fp_agreement','mean_fp_agreement_improvement','mean_jsd_improvement','mean_boundary_acc_dev_improvement','mean_boundary_rate_dev_improvement']
    lines.append(md_table(group, group_cols, max_rows=200))
    lines.append('')
    lines.append('## Pairwise model-level rows')
    pair_cols = ['model_tag','dataset','base_method','n','base_accuracy','softprompt_accuracy','accuracy_improvement','base_ece','softprompt_ece','ece_improvement','base_prediction_agreement_with_fp','softprompt_prediction_agreement_with_fp','prediction_agreement_with_fp_improvement','mean_jsd_to_fp_improvement','boundary_acc_deviation_from_fp_improvement','boundary_rate_deviation_from_fp_improvement']
    lines.append(md_table(df.sort_values(['dataset','base_method','model_tag']) if not df.empty else df, pair_cols, max_rows=300))
    lines.append('')
    lines.append('## Interpretation')
    lines.append('- If both `gptq4_random_qa` and `gptq4_dpq_v2safe_s128_r75` improve under soft-prompting, post-calibration is complementary to calibration-data selection rather than a replacement.')
    lines.append('- If `DPQ + softprompt` keeps better FP agreement or lower SQuAD2 boundary deviation than `RandomQA + softprompt`, the result supports the claim that pre-quantization preservation and post-hoc repair address different failure modes.')
    lines.append('- If flexible post-hoc gains accuracy but loses FP agreement, report this as decision-surface movement rather than pure uncertainty restoration.')
    (out_dir / 'softprompt_representative_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'[saved] {out_dir / "softprompt_pairwise_gain.csv"}')
    print(f'[saved] {out_dir / "softprompt_group_summary.csv"}')
    print(f'[saved] {out_dir / "softprompt_representative_report.md"}')


if __name__ == '__main__':
    main()
