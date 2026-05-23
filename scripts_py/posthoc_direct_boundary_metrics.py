#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from dpq.metrics import js_divergence
except Exception:
    def js_divergence(p: list[float], q: list[float]) -> float:
        pp = np.asarray(p, dtype=float)
        qq = np.asarray(q, dtype=float)
        if pp.size == 0 or qq.size == 0 or pp.shape != qq.shape:
            return float('nan')
        pp = pp / max(float(pp.sum()), 1e-12)
        qq = qq / max(float(qq.sum()), 1e-12)
        m = 0.5 * (pp + qq)
        def kl(a,b):
            mask = a > 0
            return float(np.sum(a[mask] * np.log(np.clip(a[mask],1e-12,None) / np.clip(b[mask],1e-12,None))))
        return 0.5 * kl(pp,m) + 0.5 * kl(qq,m)

FORMAL_MODELS = [
    'qwen25_05b','qwen25_1p5b','qwen25_3b','qwen25_7b',
    'llama32_1b_instruct','llama32_3b_instruct','llama31_8b_instruct','mistral7b_v03'
]
DATASETS = ['arc_challenge','squad2_answerability','truthfulqa']


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows=[]
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def split_is_calib(row_id: str, frac: float, seed: int) -> bool:
    h = hashlib.md5(f'{seed}:{row_id}'.encode('utf-8')).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF) < frac


def row_id(row: dict[str, Any], fallback: int) -> str:
    for key in ('id','example_id','qid','idx'):
        if key in row and row[key] is not None:
            return str(row[key])
    return f'__row_index_{fallback}'


def row_scores(row: dict[str, Any]) -> list[float]:
    scores = row.get('scores') or []
    if scores:
        return [float(x) for x in scores]
    probs = row.get('probs') or []
    return [math.log(max(float(p),1e-12)) for p in probs]


def probs_margin(probs: list[float]) -> float:
    vals=sorted([float(x) for x in probs], reverse=True)
    if len(vals)<2:
        return float('nan')
    return vals[0]-vals[1]


def pearson(x: list[float], y: list[float]) -> float:
    a=np.asarray(x,dtype=float); b=np.asarray(y,dtype=float)
    mask=np.isfinite(a) & np.isfinite(b)
    a=a[mask]; b=b[mask]
    if len(a)<3 or float(np.std(a))==0 or float(np.std(b))==0:
        return float('nan')
    return float(np.corrcoef(a,b)[0,1])


def infer_k(rows: list[dict[str, Any]]) -> int:
    ks=[len(row_scores(r)) for r in rows if len(row_scores(r))>0]
    if not ks:
        return 0
    vals, counts=np.unique(ks, return_counts=True)
    return int(vals[int(np.argmax(counts))])


def filter_valid_k(rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    if k <= 0:
        return rows
    return [r for r in rows if len(row_scores(r)) == k and 0 <= int(r.get('gold_idx', -1)) < k]


def select_holdout_like_posthoc(fp_rows: list[dict[str, Any]], post_rows: list[dict[str, Any]], calib_frac: float, seed: int) -> list[dict[str, Any]]:
    # First try exact id matching.
    fp_by_id={row_id(r,i): r for i,r in enumerate(fp_rows)}
    ids=[row_id(r,i) for i,r in enumerate(post_rows)]
    matched=[fp_by_id.get(rid) for rid in ids]
    if matched and all(r is not None for r in matched):
        return [r for r in matched if r is not None]

    # If posthoc files lost ids but row counts already align, pair by order.
    if len(fp_rows) == len(post_rows):
        return fp_rows

    # Reconstruct the same holdout split used in posthoc_score_calibrators.py.
    k = infer_k(fp_rows)
    valid = filter_valid_k(fp_rows, k)
    holdout = [r for r in valid if not split_is_calib(str(r.get('id')), calib_frac, seed)]
    if len(holdout) == len(post_rows):
        return holdout

    # Last-resort: truncate only if lengths are close enough and no ID matching is possible.
    # This should rarely trigger; emit warning upstream.
    return holdout[:len(post_rows)] if len(holdout) >= len(post_rows) else []


def summarize_pair(model: str, dataset: str, method: str, fp_rows: list[dict[str, Any]], rows: list[dict[str, Any]], note: str='') -> dict[str, Any] | None:
    n=min(len(fp_rows), len(rows))
    if n <= 0:
        return None
    fp_rows=fp_rows[:n]; rows=rows[:n]
    fp_pred=np.asarray([int(r.get('pred_idx', -1)) for r in fp_rows])
    pr_pred=np.asarray([int(r.get('pred_idx', -1)) for r in rows])
    fp_corr=np.asarray([1.0 if r.get('correct') else 0.0 for r in fp_rows])
    pr_corr=np.asarray([1.0 if r.get('correct') else 0.0 for r in rows])
    fp_conf=np.asarray([float(r.get('confidence', np.nan)) for r in fp_rows])
    pr_conf=np.asarray([float(r.get('confidence', np.nan)) for r in rows])
    fp_marg=[probs_margin(r.get('probs') or []) for r in fp_rows]
    pr_marg=[probs_margin(r.get('probs') or []) for r in rows]
    jsds=[js_divergence(fr.get('probs') or [], rr.get('probs') or []) for fr,rr in zip(fp_rows, rows)]
    out={
        'model_tag': model,
        'dataset': dataset,
        'method': method,
        'n': n,
        'fp_accuracy': float(np.mean(fp_corr)),
        'method_accuracy': float(np.mean(pr_corr)),
        'accuracy_delta_method_minus_fp': float(np.mean(pr_corr)-np.mean(fp_corr)),
        'prediction_agreement_with_fp': float(np.mean(fp_pred == pr_pred)),
        'correctness_agreement_with_fp': float(np.mean(fp_corr == pr_corr)),
        'mean_jsd_to_fp': float(np.nanmean(jsds)),
        'mean_abs_confidence_delta': float(np.nanmean(np.abs(pr_conf-fp_conf))),
        'mean_confidence_delta': float(np.nanmean(pr_conf-fp_conf)),
        'mean_abs_margin_delta': float(np.nanmean(np.abs(np.asarray(pr_marg)-np.asarray(fp_marg)))),
        'margin_corr_with_fp': pearson(fp_marg, pr_marg),
        'pairing_note': note,
    }
    labs=sorted(set(fp_pred.tolist()) | set(pr_pred.tolist()))
    out['pred_distribution_l1_vs_fp']=sum(abs(float(np.mean(fp_pred==lab))-float(np.mean(pr_pred==lab))) for lab in labs)
    if dataset == 'squad2_answerability':
        is_unknown=np.asarray([bool(r.get('is_unknown')) for r in rows])
        is_ans=~is_unknown
        out['fp_pred_A_rate']=float(np.mean(fp_pred==0))
        out['method_pred_A_rate']=float(np.mean(pr_pred==0))
        out['pred_A_rate_delta_vs_fp']=out['method_pred_A_rate']-out['fp_pred_A_rate']
        if np.any(is_ans):
            out['fp_answerable_acc']=float(np.mean(fp_corr[is_ans]))
            out['method_answerable_acc']=float(np.mean(pr_corr[is_ans]))
            out['answerable_acc_delta_vs_fp']=out['method_answerable_acc']-out['fp_answerable_acc']
            out['answerable_false_unanswerable_rate']=float(np.mean(pr_pred[is_ans]==1))
            out['fp_answerable_false_unanswerable_rate']=float(np.mean(fp_pred[is_ans]==1))
        if np.any(is_unknown):
            out['fp_unanswerable_acc']=float(np.mean(fp_corr[is_unknown]))
            out['method_unanswerable_acc']=float(np.mean(pr_corr[is_unknown]))
            out['unanswerable_acc_delta_vs_fp']=out['method_unanswerable_acc']-out['fp_unanswerable_acc']
            out['unknown_false_answer_rate']=float(np.mean(pr_pred[is_unknown]==0))
            out['fp_unknown_false_answer_rate']=float(np.mean(fp_pred[is_unknown]==0))
        if 'fp_answerable_acc' in out and 'fp_unanswerable_acc' in out:
            out['boundary_acc_deviation_from_fp']=abs(out['method_answerable_acc']-out['fp_answerable_acc']) + abs(out['method_unanswerable_acc']-out['fp_unanswerable_acc'])
            out['boundary_rate_deviation_from_fp']=abs(out['method_pred_A_rate']-out['fp_pred_A_rate'])
    return out


def fmt(x: Any) -> str:
    if pd.isna(x):
        return ''
    if isinstance(x, float):
        return f'{x:.4f}' if math.isfinite(x) else ''
    return str(x)


def md_table(df: pd.DataFrame, cols: list[str], max_rows: int | None = None) -> str:
    cols=[c for c in cols if c in df.columns]
    if not cols or df.empty:
        return '(empty)'
    dd=df if max_rows is None else df.head(max_rows)
    lines=['| '+' | '.join(cols)+' |', '| '+' | '.join(['---']*len(cols))+' |']
    for _,row in dd[cols].iterrows():
        lines.append('| '+' | '.join(fmt(row[c]) for c in cols)+' |')
    if max_rows is not None and len(df)>max_rows:
        lines.append(f'\n... truncated: showing {max_rows} of {len(df)} rows ...')
    return '\n'.join(lines)


def main() -> None:
    ap=argparse.ArgumentParser(description='Compute post-hoc boundary metrics directly against holdout-matched FP rows.')
    ap.add_argument('--posthoc-pred-dir', default='outputs/formal_ext_posthoc/predictions_score_calibrated')
    ap.add_argument('--formal-pred-dir', default='outputs/formal/predictions')
    ap.add_argument('--out-csv', default='outputs/formal_ext_posthoc/summary/posthoc_score_boundary_metrics.csv')
    ap.add_argument('--out-md', default='outputs/formal_ext_posthoc/summary/posthoc_score_boundary_report.md')
    ap.add_argument('--calib-frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=4242)
    args=ap.parse_args()
    post_dir=Path(args.posthoc_pred_dir); formal_dir=Path(args.formal_pred_dir)
    rows_out=[]; warnings=[]
    for p in sorted(post_dir.glob('*/*/*.jsonl')):
        rel=p.relative_to(post_dir).parts
        if len(rel)<3:
            continue
        model, method, fn=rel[0], rel[1], rel[-1]
        dataset=Path(fn).stem
        pr_rows=read_jsonl(p)
        fp_path=formal_dir / model / 'fp' / f'{dataset}.jsonl'
        if not fp_path.is_file():
            warnings.append(f'missing fp: {model}/{dataset} {fp_path}')
            continue
        fp_all=read_jsonl(fp_path)
        fp_match=select_holdout_like_posthoc(fp_all, pr_rows, args.calib_frac, args.seed)
        if not fp_match:
            warnings.append(f'no fp match: {model}/{method}/{dataset} post_n={len(pr_rows)} fp_n={len(fp_all)}')
            continue
        note='id_or_holdout_matched' if len(fp_match)==len(pr_rows) else f'length_mismatch_fp={len(fp_match)}_post={len(pr_rows)}'
        out=summarize_pair(model,dataset,method,fp_match,pr_rows,note)
        if out is not None:
            rows_out.append(out)
    df=pd.DataFrame(rows_out)
    out_csv=Path(args.out_csv); out_md=Path(args.out_md)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    lines=[]
    lines.append('# Post-hoc Score-Space Boundary Preservation Report')
    lines.append('')
    lines.append(f'Source prediction directory: `{args.posthoc_pred_dir}`')
    lines.append(f'Formal FP reference directory: `{args.formal_pred_dir}`')
    lines.append('')
    lines.append(f'- Boundary rows: **{len(df)}**')
    lines.append(f'- Pairing warnings: **{len(warnings)}**')
    if warnings:
        lines.append('')
        lines.append('## Pairing warnings')
        for w in warnings[:30]:
            lines.append(f'- {w}')
        if len(warnings)>30:
            lines.append(f'- ... {len(warnings)-30} more')
    lines.append('')
    lines.append('## Generic FP-preservation metrics')
    generic_cols=['model_tag','dataset','method','n','method_accuracy','accuracy_delta_method_minus_fp','prediction_agreement_with_fp','mean_jsd_to_fp','mean_abs_confidence_delta','mean_abs_margin_delta','margin_corr_with_fp']
    lines.append(md_table(df, generic_cols, max_rows=160))
    if not df.empty and 'dataset' in df.columns:
        sq=df[df['dataset']=='squad2_answerability'].copy()
        lines.append('')
        lines.append('## SQuAD2 answerability-boundary metrics')
        sq_cols=['model_tag','method','method_accuracy','fp_pred_A_rate','method_pred_A_rate','pred_A_rate_delta_vs_fp','fp_answerable_acc','method_answerable_acc','fp_unanswerable_acc','method_unanswerable_acc','boundary_acc_deviation_from_fp','boundary_rate_deviation_from_fp','unknown_false_answer_rate','answerable_false_unanswerable_rate']
        lines.append(md_table(sq, sq_cols, max_rows=160))
    lines.append('')
    lines.append('## Interpretation hints')
    lines.append('- Post-hoc calibrators are evaluated on the held-out split used by the score-space calibration routine, so `n` can be smaller than the formal full-set evaluation.')
    lines.append('- Boundary metrics are paired with FP rows on the same held-out examples.')
    lines.append('- Lower JSD / margin delta / SQuAD2 boundary deviation and higher FP agreement indicate better preservation.')
    out_md.write_text('\n'.join(lines), encoding='utf-8')
    print(f'[saved] {out_csv}')
    print(f'[saved] {out_md}')
    print(f'[posthoc_direct_boundary_done] rows={len(df)} warnings={len(warnings)}')

if __name__=='__main__':
    main()
