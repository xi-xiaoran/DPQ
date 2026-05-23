#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from dpq.io import read_jsonl, write_jsonl, ensure_dir, safe_name
from dpq.metrics import entropy
from dpq.modeling import scores_to_probs


def split_is_calib(row_id: str, frac: float, seed: int) -> bool:
    h = hashlib.md5(f'{seed}:{row_id}'.encode('utf-8')).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF) < frac


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.nan_to_num(x, nan=-1e9, neginf=-1e9, posinf=1e9)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    z = np.sum(e, axis=-1, keepdims=True)
    return e / np.clip(z, 1e-12, None)


def row_scores(row: dict[str, Any]) -> list[float]:
    scores = row.get('scores', [])
    if scores:
        return [float(x) for x in scores]
    probs = [float(x) for x in row.get('probs', [])]
    return [math.log(max(p, 1e-12)) for p in probs]


def infer_k(rows: list[dict[str, Any]]) -> int:
    ks = [len(row_scores(r)) for r in rows if len(row_scores(r)) > 0]
    if not ks:
        return 0
    vals, counts = np.unique(ks, return_counts=True)
    return int(vals[int(np.argmax(counts))])


def filter_k(rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    return [r for r in rows if len(row_scores(r)) == k and 0 <= int(r.get('gold_idx', -1)) < k]


def nll_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    p = softmax_np(logits)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)))) if len(y) else float('inf')


def apply_probs_to_row(row: dict[str, Any], probs: list[float], method_name: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    rr = dict(row)
    pred_idx = int(np.argmax(probs)) if probs else -1
    gold_idx = int(rr.get('gold_idx', -1))
    rr['probs'] = [float(x) for x in probs]
    rr['scores'] = [float(math.log(max(x, 1e-12))) for x in probs]
    rr['pred_idx'] = pred_idx
    rr['correct'] = bool(pred_idx == gold_idx)
    rr['confidence'] = float(probs[pred_idx]) if 0 <= pred_idx < len(probs) else float('nan')
    rr['entropy'] = entropy(probs) if probs else float('nan')
    rr['method'] = method_name
    rr['posthoc_calibrated'] = True
    if extra:
        rr.update(extra)
    return rr


@dataclass
class FittedCalibrator:
    name: str
    transform: Callable[[np.ndarray], np.ndarray]
    meta: dict[str, Any]


def fit_vector_scaling(X: np.ndarray, y: np.ndarray, steps: int = 800, lr: float = 0.05, l2: float = 1e-3) -> FittedCalibrator:
    import torch
    k = X.shape[1]
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    log_scale = torch.zeros(k, requires_grad=True)
    bias = torch.zeros(k, requires_grad=True)
    opt = torch.optim.Adam([log_scale, bias], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        logits = X_t * torch.exp(log_scale).unsqueeze(0) + bias.unsqueeze(0)
        loss = torch.nn.functional.cross_entropy(logits, y_t)
        loss = loss + l2 * ((log_scale ** 2).mean() + (bias ** 2).mean())
        loss.backward()
        opt.step()
    scale_np = torch.exp(log_scale).detach().cpu().numpy()
    bias_np = bias.detach().cpu().numpy()
    def transform(Z: np.ndarray) -> np.ndarray:
        return Z * scale_np[None, :] + bias_np[None, :]
    return FittedCalibrator('vector', transform, {'scale': scale_np.tolist(), 'bias': bias_np.tolist()})


def fit_matrix_scaling(X: np.ndarray, y: np.ndarray, steps: int = 800, lr: float = 0.03, l2: float = 1e-2) -> FittedCalibrator:
    import torch
    k = X.shape[1]
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    W = torch.eye(k, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(k, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    I = torch.eye(k, dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad()
        logits = X_t @ W + b
        loss = torch.nn.functional.cross_entropy(logits, y_t)
        loss = loss + l2 * (((W - I) ** 2).mean() + (b ** 2).mean())
        loss.backward()
        opt.step()
    W_np = W.detach().cpu().numpy()
    b_np = b.detach().cpu().numpy()
    def transform(Z: np.ndarray) -> np.ndarray:
        return Z @ W_np + b_np[None, :]
    return FittedCalibrator('matrix', transform, {'W': W_np.tolist(), 'bias': b_np.tolist()})


def fit_dirichlet_calibration(X: np.ndarray, y: np.ndarray, steps: int = 800, lr: float = 0.03, l2: float = 1e-2) -> FittedCalibrator:
    import torch
    p = softmax_np(X)
    F = np.log(np.clip(p, 1e-12, 1.0))
    k = F.shape[1]
    F_t = torch.tensor(F, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    W = torch.eye(k, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(k, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    I = torch.eye(k, dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad()
        logits = F_t @ W + b
        loss = torch.nn.functional.cross_entropy(logits, y_t)
        loss = loss + l2 * (((W - I) ** 2).mean() + (b ** 2).mean())
        loss.backward()
        opt.step()
    W_np = W.detach().cpu().numpy()
    b_np = b.detach().cpu().numpy()
    def transform(Z: np.ndarray) -> np.ndarray:
        pp = softmax_np(Z)
        FF = np.log(np.clip(pp, 1e-12, 1.0))
        return FF @ W_np + b_np[None, :]
    return FittedCalibrator('dirichlet', transform, {'W': W_np.tolist(), 'bias': b_np.tolist()})


def fit_isotonic_ovr(X: np.ndarray, y: np.ndarray) -> FittedCalibrator:
    try:
        from sklearn.isotonic import IsotonicRegression
    except Exception as e:
        raise RuntimeError('scikit-learn IsotonicRegression is required for isotonic calibration') from e
    p = softmax_np(X)
    k = p.shape[1]
    models = []
    for c in range(k):
        yy = (y == c).astype(float)
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(p[:, c], yy)
        models.append(iso)
    def transform(Z: np.ndarray) -> np.ndarray:
        pp = softmax_np(Z)
        outs = []
        for c, iso in enumerate(models):
            outs.append(iso.predict(pp[:, c]))
        outp = np.stack(outs, axis=1)
        outp = np.clip(outp, 1e-12, None)
        outp = outp / outp.sum(axis=1, keepdims=True)
        return np.log(outp)
    return FittedCalibrator('isotonic_ovr', transform, {'note': 'one-vs-rest isotonic regression, renormalized'})


def fit_adaptive_temperature(X: np.ndarray, y: np.ndarray, bins: int = 5) -> FittedCalibrator:
    p = softmax_np(X)
    conf = p.max(axis=1)
    # quantile bins; fallback to equal width when duplicates collapse
    qs = np.quantile(conf, np.linspace(0, 1, bins + 1))
    qs[0] = -1e-9
    qs[-1] = 1.000000001
    if len(np.unique(qs)) < 3:
        qs = np.linspace(0, 1.000000001, bins + 1)
        qs[0] = -1e-9
    grid = np.array([0.25, 0.35, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0], dtype=float)
    bin_t = []
    for i in range(len(qs) - 1):
        mask = (conf >= qs[i]) & (conf < qs[i + 1])
        if mask.sum() < 5:
            bin_t.append(1.0)
            continue
        vals = []
        for t in grid:
            vals.append(nll_from_logits(X[mask] / t, y[mask]))
        bin_t.append(float(grid[int(np.argmin(vals))]))
    def transform(Z: np.ndarray) -> np.ndarray:
        pp = softmax_np(Z)
        cc = pp.max(axis=1)
        out = Z.copy()
        for i, t in enumerate(bin_t):
            mask = (cc >= qs[i]) & (cc < qs[i + 1])
            out[mask] = Z[mask] / max(t, 1e-6)
        return out
    return FittedCalibrator('adaptive_temp', transform, {'edges': qs.tolist(), 'temperatures': bin_t})


def fit_option_bias_correction(X: np.ndarray, y: np.ndarray, uniform_target: bool = True) -> FittedCalibrator:
    p = softmax_np(X)
    pred_prior = np.clip(p.mean(axis=0), 1e-8, 1.0)
    if uniform_target:
        target = np.ones_like(pred_prior) / len(pred_prior)
    else:
        counts = np.bincount(y, minlength=len(pred_prior)).astype(float) + 1.0
        target = counts / counts.sum()
    bias = np.log(target) - np.log(pred_prior)
    # Center for numerical stability; argmax unaffected by constant shifts.
    bias = bias - bias.mean()
    def transform(Z: np.ndarray) -> np.ndarray:
        return Z + bias[None, :]
    return FittedCalibrator('option_bias', transform, {'bias': bias.tolist(), 'target': target.tolist(), 'pred_prior': pred_prior.tolist()})


def fit_calibrator(name: str, X: np.ndarray, y: np.ndarray) -> FittedCalibrator:
    if name == 'vector':
        return fit_vector_scaling(X, y)
    if name == 'matrix':
        return fit_matrix_scaling(X, y)
    if name == 'dirichlet':
        return fit_dirichlet_calibration(X, y)
    if name == 'isotonic':
        return fit_isotonic_ovr(X, y)
    if name == 'adaptive_temp':
        return fit_adaptive_temperature(X, y)
    if name == 'option_bias':
        return fit_option_bias_correction(X, y, uniform_target=True)
    raise ValueError(f'Unknown calibrator: {name}')


def parse_methods(s: str) -> set[str] | None:
    s = (s or '').strip()
    if not s or s.lower() in {'all', '*'}:
        return None
    return {x.strip() for x in s.split(',') if x.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description='Post-hoc score/probability calibrators from cached option scores.')
    ap.add_argument('--pred-dir', default='outputs/formal/predictions')
    ap.add_argument('--out-pred-dir', default='outputs/formal_ext_posthoc/predictions_score_calibrated')
    ap.add_argument('--out-meta', default='outputs/formal_ext_posthoc/summary/posthoc_score_meta.csv')
    ap.add_argument('--base-methods', default='gptq4_wikitext,gptq4_random_qa,gptq4_dpq_v2safe_s128_r75')
    ap.add_argument('--calibrators', default='vector,matrix,dirichlet,isotonic,adaptive_temp,option_bias')
    ap.add_argument('--calib-frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--min-calib', type=int, default=20)
    ap.add_argument('--write-base-holdout', action='store_true', default=True)
    args = ap.parse_args()

    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_pred_dir)
    ensure_dir(out_dir)
    ensure_dir(Path(args.out_meta).parent)
    base_methods = parse_methods(args.base_methods)
    calibrators = [x.strip() for x in args.calibrators.split(',') if x.strip()]
    meta = []

    for p in sorted(pred_dir.glob('*/*/*.jsonl')):
        rows0 = read_jsonl(str(p))
        if not rows0:
            continue
        model = str(rows0[0].get('model_tag') or p.parts[-3])
        method = str(rows0[0].get('method') or p.parts[-2])
        dataset = str(rows0[0].get('dataset') or p.stem)
        if method == 'fp':
            continue
        if base_methods is not None and method not in base_methods:
            continue
        k = infer_k(rows0)
        rows = filter_k(rows0, k)
        if len(rows) != len(rows0):
            print(f'[warn] {model}/{method}/{dataset}: filtered variable-K or invalid rows {len(rows0)} -> {len(rows)} (K={k})')
        calib = [r for r in rows if split_is_calib(str(r.get('id')), args.calib_frac, args.seed)]
        holdout = [r for r in rows if not split_is_calib(str(r.get('id')), args.calib_frac, args.seed)]
        if len(calib) < args.min_calib or not holdout:
            print(f'[skip_small] {model}/{method}/{dataset}: calib={len(calib)} holdout={len(holdout)}')
            continue
        X = np.asarray([row_scores(r) for r in calib], dtype=float)
        y = np.asarray([int(r.get('gold_idx')) for r in calib], dtype=int)
        H = np.asarray([row_scores(r) for r in holdout], dtype=float)
        if args.write_base_holdout:
            base_path = out_dir / safe_name(model) / safe_name(method) / f'{safe_name(dataset)}.jsonl'
            write_jsonl(base_path, holdout)

        raw_calib_nll = nll_from_logits(X, y)
        for cname in calibrators:
            try:
                fitted = fit_calibrator(cname, X, y)
                cal_logits = fitted.transform(X)
                hold_logits = fitted.transform(H)
            except Exception as e:
                print(f'[calibrator_error] {model}/{method}/{dataset}/{cname}: {repr(e)}')
                meta.append({'model_tag': model, 'dataset': dataset, 'method': method, 'posthoc_method': cname, 'status': 'ERROR', 'error': repr(e)})
                continue
            new_method = f'{method}_{cname}'
            out_rows = []
            probs = softmax_np(hold_logits)
            for r, pr in zip(holdout, probs):
                out_rows.append(apply_probs_to_row(r, pr.tolist(), new_method, {'posthoc_family': cname}))
            out_path = out_dir / safe_name(model) / safe_name(new_method) / f'{safe_name(dataset)}.jsonl'
            write_jsonl(out_path, out_rows)
            meta.append({
                'model_tag': model,
                'dataset': dataset,
                'method': method,
                'posthoc_method': cname,
                'scaled_method': new_method,
                'status': 'OK',
                'k': k,
                'calib_n': len(calib),
                'holdout_n': len(holdout),
                'raw_calib_nll': raw_calib_nll,
                'posthoc_calib_nll': nll_from_logits(cal_logits, y),
                'meta_json': json.dumps(fitted.meta)[:2000],
            })
            print(f'[posthoc_score] {model}/{dataset}/{method}/{cname}: calib={len(calib)} holdout={len(holdout)}')
    pd.DataFrame(meta).to_csv(args.out_meta, index=False)
    print(f'[saved] {args.out_meta}')
    print(f'[saved_predictions] {out_dir}')


if __name__ == '__main__':
    main()
