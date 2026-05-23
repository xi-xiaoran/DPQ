#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def safe_name(s: str) -> str:
    return ''.join(c if c.isalnum() or c in '._-+' else '_' for c in str(s))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def split_is_calib(row_id: str, frac: float, seed: int) -> bool:
    h = hashlib.md5(f'{seed}:{row_id}'.encode('utf-8')).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF) < frac


def label_dist(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    cnt = Counter(int(r.get('gold_idx', -999)) for r in rows)
    out: dict[str, Any] = {'n': n}
    for k, v in sorted(cnt.items()):
        out[f'label_{k}_n'] = v
        out[f'label_{k}_frac'] = v / n if n else float('nan')
    if n:
        out['majority_label'] = max(cnt, key=cnt.get)
        out['majority_frac'] = max(cnt.values()) / n
        out['num_labels'] = len(cnt)
    else:
        out['majority_label'] = None
        out['majority_frac'] = float('nan')
        out['num_labels'] = 0
    return out


def pred_dist(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    cnt = Counter(int(r.get('pred_idx', -999)) for r in rows)
    out: dict[str, Any] = {'n': n}
    for k, v in sorted(cnt.items()):
        out[f'pred_{k}_n'] = v
        out[f'pred_{k}_frac'] = v / n if n else float('nan')
    if n:
        out['majority_pred'] = max(cnt, key=cnt.get)
        out['majority_pred_frac'] = max(cnt.values()) / n
        out['num_pred_labels'] = len(cnt)
    else:
        out['majority_pred'] = None
        out['majority_pred_frac'] = float('nan')
        out['num_pred_labels'] = 0
    return out


def accuracy(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return float('nan')
    return float(np.mean([bool(r.get('correct', int(r.get('pred_idx', -1)) == int(r.get('gold_idx', -2)))) for r in rows]))


def avg_conf(rows: list[dict[str, Any]]) -> float:
    vals = []
    for r in rows:
        try:
            vals.append(float(r.get('confidence')))
        except Exception:
            pass
    return float(np.mean(vals)) if vals else float('nan')


def row_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(r.get('id')): r for r in rows if r.get('id') is not None}


def method_family(method: str) -> tuple[str, str]:
    suffixes = ['adaptive_temp', 'option_bias', 'dirichlet', 'isotonic', 'matrix', 'vector']
    for suf in suffixes:
        if method.endswith('_' + suf):
            return method[:-(len(suf) + 1)], suf
    return method, 'base'


def maybe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float('nan')


def main() -> None:
    ap = argparse.ArgumentParser(description='Sanity checks for post-hoc score calibration results.')
    ap.add_argument('--formal-pred-dir', default='outputs/formal/predictions')
    ap.add_argument('--posthoc-pred-dir', default='outputs/formal_ext_posthoc/predictions_score_calibrated')
    ap.add_argument('--meta-csv', default='outputs/formal_ext_posthoc/summary/posthoc_score_meta.csv')
    ap.add_argument('--boundary-csv', default='outputs/formal_ext_posthoc/summary/posthoc_score_boundary_metrics.csv')
    ap.add_argument('--out-dir', default='outputs/formal_ext_posthoc/sanity_checks')
    ap.add_argument('--calib-frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--collapse-threshold', type=float, default=0.90)
    ap.add_argument('--suspicious-accuracy-threshold', type=float, default=0.95)
    ap.add_argument('--large-accuracy-jump', type=float, default=0.25)
    args = ap.parse_args()

    formal_dir = Path(args.formal_pred_dir)
    posthoc_dir = Path(args.posthoc_pred_dir)
    meta_path = Path(args.meta_csv)
    boundary_path = Path(args.boundary_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(meta_path) if meta_path.exists() else pd.DataFrame()
    ok_meta = meta[meta.get('status', pd.Series([], dtype=str)).astype(str).eq('OK')].copy() if not meta.empty else pd.DataFrame()

    leakage_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    compare_rows: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []

    # Check every base method/dataset/model available in meta.
    for _, m in ok_meta.iterrows():
        model = str(m['model_tag'])
        dataset = str(m['dataset'])
        base_method = str(m['method'])
        posthoc_method = str(m.get('scaled_method') or f"{base_method}_{m['posthoc_method']}")
        family = str(m.get('posthoc_method') or method_family(posthoc_method)[1])

        base_formal_path = formal_dir / safe_name(model) / safe_name(base_method) / f'{safe_name(dataset)}.jsonl'
        base_holdout_path = posthoc_dir / safe_name(model) / safe_name(base_method) / f'{safe_name(dataset)}.jsonl'
        post_path = posthoc_dir / safe_name(model) / safe_name(posthoc_method) / f'{safe_name(dataset)}.jsonl'

        base_full = read_jsonl(base_formal_path)
        base_holdout_written = read_jsonl(base_holdout_path)
        post_rows = read_jsonl(post_path)
        if not base_full or not post_rows:
            leakage_rows.append({
                'model_tag': model, 'dataset': dataset, 'base_method': base_method,
                'posthoc_method': posthoc_method, 'family': family,
                'status': 'MISSING_INPUT', 'base_full_n': len(base_full), 'posthoc_n': len(post_rows),
            })
            continue

        calib_ids = {str(r.get('id')) for r in base_full if split_is_calib(str(r.get('id')), args.calib_frac, args.seed)}
        holdout_ids = {str(r.get('id')) for r in base_full if not split_is_calib(str(r.get('id')), args.calib_frac, args.seed)}
        post_ids = {str(r.get('id')) for r in post_rows}
        written_holdout_ids = {str(r.get('id')) for r in base_holdout_written}

        leak_ids = post_ids & calib_ids
        missing_holdout = holdout_ids - post_ids
        extra_ids = post_ids - holdout_ids
        duplicate_ids = len(post_rows) - len(post_ids)
        status = 'PASS'
        if leak_ids or extra_ids or duplicate_ids:
            status = 'FAIL'
        elif missing_holdout:
            # Missing holdout could happen only if variable-K filtering removed rows; warn but do not fail.
            status = 'WARN_MISSING_HOLDOUT'
        if written_holdout_ids and written_holdout_ids != post_ids and status == 'PASS':
            status = 'WARN_BASE_HOLDOUT_MISMATCH'

        leakage_rows.append({
            'model_tag': model, 'dataset': dataset, 'base_method': base_method,
            'posthoc_method': posthoc_method, 'family': family,
            'status': status,
            'base_full_n': len(base_full),
            'calib_n_recomputed': len(calib_ids),
            'holdout_n_recomputed': len(holdout_ids),
            'posthoc_n': len(post_rows),
            'base_holdout_written_n': len(base_holdout_written),
            'leaked_calib_ids_n': len(leak_ids),
            'extra_ids_n': len(extra_ids),
            'missing_holdout_ids_n': len(missing_holdout),
            'duplicate_ids_n': duplicate_ids,
            'meta_calib_n': m.get('calib_n', ''),
            'meta_holdout_n': m.get('holdout_n', ''),
        })

        base_by = row_by_id(base_full)
        base_holdout = [base_by[i] for i in sorted(post_ids) if i in base_by]
        post_by = row_by_id(post_rows)
        paired_ids = [i for i in sorted(post_ids) if i in base_by and i in post_by]
        paired_base = [base_by[i] for i in paired_ids]
        paired_post = [post_by[i] for i in paired_ids]

        for split_name, split_rows in [('full', base_full), ('calib', [r for r in base_full if str(r.get('id')) in calib_ids]), ('holdout_base', paired_base), ('holdout_posthoc', paired_post)]:
            rr = {'model_tag': model, 'dataset': dataset, 'base_method': base_method, 'posthoc_method': posthoc_method, 'family': family, 'split': split_name}
            rr.update(label_dist(split_rows))
            label_rows.append(rr)

        base_pred_info = {'model_tag': model, 'dataset': dataset, 'base_method': base_method, 'posthoc_method': base_method, 'family': 'base', 'source': 'base_holdout'}
        base_pred_info.update(pred_dist(paired_base))
        base_pred_info['accuracy'] = accuracy(paired_base)
        base_pred_info['mean_confidence'] = avg_conf(paired_base)
        pred_rows.append(base_pred_info)

        post_pred_info = {'model_tag': model, 'dataset': dataset, 'base_method': base_method, 'posthoc_method': posthoc_method, 'family': family, 'source': 'posthoc_holdout'}
        post_pred_info.update(pred_dist(paired_post))
        post_pred_info['accuracy'] = accuracy(paired_post)
        post_pred_info['mean_confidence'] = avg_conf(paired_post)
        pred_rows.append(post_pred_info)

        flips = []
        correctness_flips = []
        for rb, rp in zip(paired_base, paired_post):
            flips.append(int(rb.get('pred_idx', -1)) != int(rp.get('pred_idx', -2)))
            cb = bool(rb.get('correct', int(rb.get('pred_idx', -1)) == int(rb.get('gold_idx', -2))))
            cp = bool(rp.get('correct', int(rp.get('pred_idx', -1)) == int(rp.get('gold_idx', -2))))
            correctness_flips.append(cb != cp)
        base_acc = accuracy(paired_base)
        post_acc = accuracy(paired_post)
        compare = {
            'model_tag': model, 'dataset': dataset, 'base_method': base_method,
            'posthoc_method': posthoc_method, 'family': family,
            'paired_n': len(paired_ids),
            'base_accuracy': base_acc,
            'posthoc_accuracy': post_acc,
            'accuracy_delta': post_acc - base_acc if not math.isnan(post_acc) and not math.isnan(base_acc) else float('nan'),
            'base_mean_confidence': avg_conf(paired_base),
            'posthoc_mean_confidence': avg_conf(paired_post),
            'pred_flip_rate_vs_base': float(np.mean(flips)) if flips else float('nan'),
            'correctness_flip_rate_vs_base': float(np.mean(correctness_flips)) if correctness_flips else float('nan'),
            'base_majority_pred_frac': base_pred_info.get('majority_pred_frac'),
            'posthoc_majority_pred_frac': post_pred_info.get('majority_pred_frac'),
            'posthoc_majority_pred': post_pred_info.get('majority_pred'),
            'raw_calib_nll': maybe_float(m.get('raw_calib_nll')),
            'posthoc_calib_nll': maybe_float(m.get('posthoc_calib_nll')),
            'calib_n': m.get('calib_n'),
            'holdout_n': m.get('holdout_n'),
        }
        compare['calib_nll_delta'] = compare['posthoc_calib_nll'] - compare['raw_calib_nll']
        compare_rows.append(compare)

        # Flags.
        if status.startswith('FAIL') or len(leak_ids) > 0:
            flags.append({**compare, 'flag_type': 'LEAKAGE_OR_ID_FAILURE', 'reason': status})
        if post_pred_info.get('majority_pred_frac', 0) >= args.collapse_threshold:
            flags.append({**compare, 'flag_type': 'PREDICTION_COLLAPSE', 'reason': f"majority_pred_frac={post_pred_info.get('majority_pred_frac'):.3f}"})
        if post_acc >= args.suspicious_accuracy_threshold:
            flags.append({**compare, 'flag_type': 'SUSPICIOUS_HIGH_ACCURACY', 'reason': f"posthoc_accuracy={post_acc:.3f}"})
        if not math.isnan(compare['accuracy_delta']) and compare['accuracy_delta'] >= args.large_accuracy_jump:
            flags.append({**compare, 'flag_type': 'LARGE_ACCURACY_JUMP', 'reason': f"accuracy_delta={compare['accuracy_delta']:.3f}"})
        if compare.get('pred_flip_rate_vs_base', 0) >= 0.50:
            flags.append({**compare, 'flag_type': 'HIGH_DECISION_FLIP_RATE', 'reason': f"flip_rate={compare['pred_flip_rate_vs_base']:.3f}"})
        if not math.isnan(compare['posthoc_calib_nll']) and compare['posthoc_calib_nll'] < 0.05:
            flags.append({**compare, 'flag_type': 'VERY_LOW_CALIB_NLL', 'reason': f"posthoc_calib_nll={compare['posthoc_calib_nll']:.4f}"})

    leakage_df = pd.DataFrame(leakage_rows)
    label_df = pd.DataFrame(label_rows)
    pred_df = pd.DataFrame(pred_rows)
    compare_df = pd.DataFrame(compare_rows)
    flags_df = pd.DataFrame(flags)

    leakage_df.to_csv(out_dir / 'posthoc_sanity_leakage.csv', index=False)
    label_df.to_csv(out_dir / 'posthoc_sanity_label_distribution.csv', index=False)
    pred_df.to_csv(out_dir / 'posthoc_sanity_prediction_distribution.csv', index=False)
    compare_df.to_csv(out_dir / 'posthoc_sanity_base_vs_posthoc.csv', index=False)
    flags_df.to_csv(out_dir / 'posthoc_sanity_flags.csv', index=False)

    # Boundary-derived flags if available.
    boundary_flags = []
    if boundary_path.exists() and boundary_path.stat().st_size > 0:
        try:
            bdf = pd.read_csv(boundary_path)
            for _, r in bdf.iterrows():
                method = str(r.get('method', ''))
                base, fam = method_family(method)
                rec = {
                    'model_tag': r.get('model_tag'), 'dataset': r.get('dataset'), 'method': method,
                    'base_method': base, 'family': fam,
                    'n': r.get('n'), 'prediction_agreement_with_fp': r.get('prediction_agreement_with_fp'),
                    'mean_jsd_to_fp': r.get('mean_jsd_to_fp'), 'mean_abs_margin_delta': r.get('mean_abs_margin_delta'),
                    'pred_A_rate_delta_vs_fp': r.get('pred_A_rate_delta_vs_fp'),
                    'boundary_acc_deviation_from_fp': r.get('boundary_acc_deviation_from_fp'),
                    'boundary_rate_deviation_from_fp': r.get('boundary_rate_deviation_from_fp'),
                }
                if maybe_float(rec['prediction_agreement_with_fp']) < 0.70:
                    boundary_flags.append({**rec, 'flag_type': 'LOW_FP_AGREEMENT'})
                if maybe_float(rec['mean_jsd_to_fp']) > 0.10:
                    boundary_flags.append({**rec, 'flag_type': 'HIGH_JSD_TO_FP'})
                if str(r.get('dataset')) == 'squad2_answerability' and maybe_float(rec['boundary_acc_deviation_from_fp']) > 0.25:
                    boundary_flags.append({**rec, 'flag_type': 'HIGH_SQUAD2_BOUNDARY_DEVIATION'})
                if str(r.get('dataset')) == 'squad2_answerability' and abs(maybe_float(rec['pred_A_rate_delta_vs_fp'])) > 0.15:
                    boundary_flags.append({**rec, 'flag_type': 'HIGH_PRED_A_SHIFT'})
            pd.DataFrame(boundary_flags).to_csv(out_dir / 'posthoc_sanity_boundary_flags.csv', index=False)
        except Exception as e:
            pd.DataFrame([{'error': repr(e)}]).to_csv(out_dir / 'posthoc_sanity_boundary_flags.csv', index=False)
    else:
        pd.DataFrame([{'note': 'boundary csv missing or empty'}]).to_csv(out_dir / 'posthoc_sanity_boundary_flags.csv', index=False)

    # Aggregate summaries.
    fam_summary = pd.DataFrame()
    if not compare_df.empty:
        fam_summary = compare_df.groupby('family').agg(
            n=('paired_n', 'count'),
            mean_accuracy_delta=('accuracy_delta', 'mean'),
            median_accuracy_delta=('accuracy_delta', 'median'),
            mean_pred_flip_rate=('pred_flip_rate_vs_base', 'mean'),
            mean_correctness_flip_rate=('correctness_flip_rate_vs_base', 'mean'),
            mean_posthoc_majority_pred_frac=('posthoc_majority_pred_frac', 'mean'),
            max_posthoc_majority_pred_frac=('posthoc_majority_pred_frac', 'max'),
            mean_calib_nll_delta=('calib_nll_delta', 'mean'),
        ).reset_index().sort_values(['mean_pred_flip_rate', 'mean_posthoc_majority_pred_frac'], ascending=False)
        fam_summary.to_csv(out_dir / 'posthoc_sanity_family_summary.csv', index=False)

    leak_fail_n = int((leakage_df['leaked_calib_ids_n'].fillna(0) > 0).sum()) if not leakage_df.empty and 'leaked_calib_ids_n' in leakage_df else 0
    id_fail_n = int(leakage_df['status'].astype(str).str.startswith('FAIL').sum()) if not leakage_df.empty else 0
    flag_n = len(flags_df)
    collapse_n = int((flags_df['flag_type'] == 'PREDICTION_COLLAPSE').sum()) if not flags_df.empty else 0
    high_acc_n = int((flags_df['flag_type'] == 'SUSPICIOUS_HIGH_ACCURACY').sum()) if not flags_df.empty else 0
    large_jump_n = int((flags_df['flag_type'] == 'LARGE_ACCURACY_JUMP').sum()) if not flags_df.empty else 0

    lines = []
    lines.append('# Post-hoc Score Calibration Sanity Checks')
    lines.append('')
    lines.append('## Overall status')
    lines.append('')
    lines.append(f'- Meta rows checked: {len(ok_meta)}')
    lines.append(f'- Leakage rows with calibration IDs in evaluation outputs: {leak_fail_n}')
    lines.append(f'- ID/status failures: {id_fail_n}')
    lines.append(f'- Total heuristic flags: {flag_n}')
    lines.append(f'- Prediction-collapse flags: {collapse_n}')
    lines.append(f'- Suspicious high-accuracy flags: {high_acc_n}')
    lines.append(f'- Large accuracy-jump flags: {large_jump_n}')
    lines.append('')
    lines.append('## Family-level behavior')
    lines.append('')
    if fam_summary.empty:
        lines.append('(No family summary available.)')
    else:
        lines.append(fam_summary.to_markdown(index=False))
    lines.append('')
    lines.append('## Interpretation guide')
    lines.append('')
    lines.append('- PASS leakage does **not** mean the calibrator is methodologically good; it only means fit/eval split IDs appear disjoint.')
    lines.append('- Prediction-collapse, very high accuracy, large accuracy jumps, high decision flips, or high JSD-to-FP indicate that a post-hoc method may be changing the decision surface rather than merely calibrating confidence.')
    lines.append('- Flexible methods such as vector/matrix/Dirichlet/isotonic should be interpreted with caution when they trigger many flags.')
    lines.append('')
    lines.append('## Output files')
    lines.append('')
    for name in [
        'posthoc_sanity_leakage.csv',
        'posthoc_sanity_label_distribution.csv',
        'posthoc_sanity_prediction_distribution.csv',
        'posthoc_sanity_base_vs_posthoc.csv',
        'posthoc_sanity_flags.csv',
        'posthoc_sanity_boundary_flags.csv',
        'posthoc_sanity_family_summary.csv',
    ]:
        lines.append(f'- `{name}`')
    (out_dir / 'posthoc_sanity_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print(f'[saved] {out_dir / "posthoc_sanity_report.md"}')
    print(f'[sanity_done] meta_rows={len(ok_meta)} leakage_rows={leak_fail_n} id_failures={id_fail_n} flags={flag_n}')


if __name__ == '__main__':
    main()
