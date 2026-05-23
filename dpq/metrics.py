from __future__ import annotations
import math
from typing import Iterable, Sequence
import numpy as np

def _arr(x):
    return np.asarray(list(x), dtype=float)

def entropy(probs: Iterable[float], eps: float=1e-12) -> float:
    p=_arr(probs); p=p[np.isfinite(p)]
    if p.size==0: return float('nan')
    p=np.clip(p, eps, 1.0); p=p/p.sum()
    return float(-(p*np.log(p)).sum())

def js_divergence(p: Sequence[float], q: Sequence[float], eps: float=1e-12) -> float:
    p=np.asarray(p, dtype=float); q=np.asarray(q, dtype=float)
    n=max(len(p),len(q))
    if n==0: return float('nan')
    pp=np.zeros(n); qq=np.zeros(n); pp[:len(p)]=p; qq[:len(q)]=q
    pp=np.clip(pp, eps, None); qq=np.clip(qq, eps, None)
    pp=pp/pp.sum(); qq=qq/qq.sum(); m=0.5*(pp+qq)
    return float(0.5*np.sum(pp*np.log(pp/m))+0.5*np.sum(qq*np.log(qq/m)))

def expected_calibration_error(confidences, correct, bins: int=15) -> float:
    c=np.asarray(confidences, dtype=float); y=np.asarray(correct, dtype=float)
    mask=np.isfinite(c)&np.isfinite(y); c=c[mask]; y=y[mask]
    if c.size==0: return float('nan')
    edges=np.linspace(0,1,bins+1); out=0.0
    for i in range(bins):
        lo,hi=edges[i],edges[i+1]
        m=(c>=lo)&(c<=hi if i==bins-1 else c<hi)
        if m.any(): out += m.mean()*abs(c[m].mean()-y[m].mean())
    return float(out)

def adaptive_ece(confidences, correct, bins: int=15) -> float:
    c=np.asarray(confidences, dtype=float); y=np.asarray(correct, dtype=float)
    mask=np.isfinite(c)&np.isfinite(y); c=c[mask]; y=y[mask]
    if c.size==0: return float('nan')
    order=np.argsort(c); c=c[order]; y=y[order]
    chunks=np.array_split(np.arange(c.size), min(bins, c.size))
    out=0.0
    for idx in chunks:
        if idx.size: out += (idx.size/c.size)*abs(c[idx].mean()-y[idx].mean())
    return float(out)

def nll_score(probs, gold, eps: float=1e-12) -> float:
    vals=[]
    for p,g in zip(probs,gold):
        try:
            vals.append(-math.log(max(float(p[int(g)]), eps)))
        except Exception:
            vals.append(float('nan'))
    return float(np.nanmean(vals)) if vals else float('nan')

def brier_score(probs, gold) -> float:
    vals=[]
    for p,g in zip(probs,gold):
        p=np.asarray(p,dtype=float); y=np.zeros_like(p)
        if 0 <= int(g) < len(p): y[int(g)]=1.0
        vals.append(float(np.sum((p-y)**2)))
    return float(np.nanmean(vals)) if vals else float('nan')

def error_auroc(conf, correct) -> float:
    # AUROC for detecting errors using uncertainty = 1-confidence.
    c=np.asarray(conf,dtype=float); y=(1-np.asarray(correct,dtype=int)).astype(int)
    mask=np.isfinite(c); c=c[mask]; y=y[mask]
    if len(np.unique(y))<2: return float('nan')
    s=1-c
    order=np.argsort(s)
    ranks=np.empty_like(order,dtype=float); ranks[order]=np.arange(1,len(s)+1)
    pos=y==1; npos=pos.sum(); nneg=(~pos).sum()
    return float((ranks[pos].sum()-npos*(npos+1)/2)/(npos*nneg))

def aurc(conf, correct) -> float:
    c=np.asarray(conf,dtype=float); y=np.asarray(correct,dtype=bool)
    mask=np.isfinite(c); c=c[mask]; y=y[mask]
    if c.size==0: return float('nan')
    order=np.argsort(-c); errors=(~y[order]).astype(float)
    risks=np.cumsum(errors)/np.arange(1,len(errors)+1)
    return float(risks.mean())

def summarize_predictions(rows: list[dict]) -> dict:
    probs=[r.get('probs') or [] for r in rows]
    gold=[]; conf=[]; corr=[]; ent=[]
    for r in rows:
        g=r.get('gold_idx', r.get('label', r.get('gold', -1)))
        gold.append(int(g) if str(g).lstrip('-').isdigit() else -1)
        p=r.get('probs') or []
        if p:
            conf.append(float(r.get('confidence', max(p))))
            pred=int(r.get('pred_idx', r.get('pred', int(np.argmax(p)))))
            corr.append(bool(r.get('correct', pred==gold[-1])))
            ent.append(entropy(p))
        else:
            conf.append(float('nan')); corr.append(False); ent.append(float('nan'))
    return {
        'n': len(rows),
        'accuracy': float(np.mean(corr)) if rows else float('nan'),
        'ece': expected_calibration_error(conf,corr),
        'adaptive_ece': adaptive_ece(conf,corr),
        'nll': nll_score(probs,gold),
        'brier': brier_score(probs,gold),
        'mean_confidence': float(np.nanmean(conf)) if conf else float('nan'),
        'mean_entropy': float(np.nanmean(ent)) if ent else float('nan'),
        'error_auroc': error_auroc(conf,corr),
        'aurc': aurc(conf,corr),
    }
