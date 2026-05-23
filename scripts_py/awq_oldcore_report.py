#!/usr/bin/env python3
import argparse, json, math, os
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

OLD3 = ['arc_challenge', 'squad2_answerability', 'truthfulqa']
METHODS = ['awq4_wikitext', 'awq4_random_qa', 'awq4_dpq_v2safe_s128_r75', 'awq4_dpq_v2safe_s128_r50']
MODELS = ['qwen25_05b','qwen25_1p5b','qwen25_3b','qwen25_7b','llama32_1b_instruct','llama32_3b_instruct','llama31_8b_instruct','mistral7b_v03']


def read_jsonl(path):
    rows=[]
    with open(path,'r',encoding='utf-8') as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
    return rows


def get_probs(r):
    p = r.get('probs', r.get('probabilities', r.get('option_probs')))
    if p is None and 'scores' in r:
        a=np.asarray(r['scores'],dtype=float); e=np.exp(a-np.max(a)); p=(e/e.sum()).tolist()
    if p is None: raise KeyError('no probs/scores')
    p=np.asarray(p,dtype=float)
    s=p.sum()
    if not np.isfinite(s) or s<=0: p=np.ones_like(p)/len(p)
    else: p=p/s
    return p


def get_label(r, nopt):
    for k in ('label','answer_idx','gold','target','correct_idx','correct_index'):
        if k in r:
            y=r[k]
            if isinstance(y,bool): return int(y)
            if isinstance(y,int): return y
            if isinstance(y,str):
                ys=y.strip()
                if ys.isdigit(): return int(ys)
                letters='ABCDEFGHIJKLMNOPQRSTUVWXYZ'
                if len(ys)==1 and ys.upper() in letters:
                    idx=letters.index(ys.upper())
                    if idx<nopt: return idx
                opts=r.get('options') or r.get('choices') or []
                for i,o in enumerate(opts):
                    if ys==str(o) or ys.lower()==str(o).lower(): return i
    if 'correct' in r and 'pred' in r:
        return int(r['pred']) if bool(r['correct']) else -1
    raise KeyError('no label')


def ece(conf, corr, bins=15):
    conf=np.asarray(conf,float); corr=np.asarray(corr,float)
    out=0.0; n=len(conf)
    for lo in np.linspace(0,1,bins,endpoint=False):
        hi=lo+1/bins
        m=(conf>=lo)&(conf<hi if hi<1 else conf<=hi)
        if m.any(): out += m.mean()*abs(conf[m].mean()-corr[m].mean())
    return float(out)


def adaptive_ece(conf,corr,bins=15):
    conf=np.asarray(conf,float); corr=np.asarray(corr,float); n=len(conf)
    if n==0: return float('nan')
    order=np.argsort(conf); chunks=np.array_split(order, min(bins,n)); out=0.0
    for idx in chunks:
        if len(idx): out += len(idx)/n * abs(conf[idx].mean()-corr[idx].mean())
    return float(out)


def jsd(p,q):
    p=np.asarray(p,float); q=np.asarray(q,float)
    L=max(len(p),len(q))
    if len(p)!=L: p=np.pad(p,(0,L-len(p)))
    if len(q)!=L: q=np.pad(q,(0,L-len(q)))
    p=p/max(p.sum(),1e-12); q=q/max(q.sum(),1e-12); m=0.5*(p+q)
    def kl(a,b):
        mask=a>0
        return float(np.sum(a[mask]*(np.log(a[mask]+1e-12)-np.log(b[mask]+1e-12))))
    return 0.5*kl(p,m)+0.5*kl(q,m)


def margin(p):
    p=np.sort(np.asarray(p,float))[::-1]
    return float(p[0]-p[1]) if len(p)>1 else float(p[0])


def metric_file(path, fp_rows=None):
    rows=read_jsonl(path)
    conf=[]; corr=[]; nll=[]; brier=[]; ent=[]; preds=[]; labels=[]; margins=[]; jsds=[]; fp_ag=[]; md=[]
    fp_by_id={}
    if fp_rows:
        for i,r in enumerate(fp_rows): fp_by_id[str(r.get('id', r.get('uid', i)))] = r
    for i,r in enumerate(rows):
        p=get_probs(r); y=get_label(r,len(p)); pred=int(np.argmax(p))
        if y<0 or y>=len(p):
            continue
        c = bool(r.get('correct', pred==y))
        conf.append(float(np.max(p))); corr.append(float(c)); preds.append(pred); labels.append(y)
        nll.append(float(-math.log(max(p[y],1e-12))))
        oh=np.zeros_like(p); oh[y]=1.0; brier.append(float(np.sum((p-oh)**2)))
        ent.append(float(-np.sum(p*np.log(p+1e-12))))
        margins.append(margin(p))
        if fp_rows:
            fr=fp_by_id.get(str(r.get('id', r.get('uid', i))))
            if fr is None and i < len(fp_rows): fr=fp_rows[i]
            if fr is not None:
                fp=get_probs(fr); fppred=int(np.argmax(fp)); fp_ag.append(float(pred==fppred)); jsds.append(jsd(p,fp)); md.append(abs(margin(p)-margin(fp)))
    d={
        'n': len(corr),
        'accuracy': float(np.mean(corr)) if corr else np.nan,
        'ece': ece(conf,corr) if corr else np.nan,
        'adaptive_ece': adaptive_ece(conf,corr) if corr else np.nan,
        'nll': float(np.mean(nll)) if nll else np.nan,
        'brier': float(np.mean(brier)) if brier else np.nan,
        'mean_confidence': float(np.mean(conf)) if conf else np.nan,
        'mean_entropy': float(np.mean(ent)) if ent else np.nan,
        'mean_margin': float(np.mean(margins)) if margins else np.nan,
        'fp_agreement': float(np.mean(fp_ag)) if fp_ag else np.nan,
        'jsd_to_fp': float(np.mean(jsds)) if jsds else np.nan,
        'margin_delta_to_fp': float(np.mean(md)) if md else np.nan,
    }
    return d


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root', default='outputs/formal_ext_awq_oldcore')
    ap.add_argument('--models', default=' '.join(MODELS))
    ap.add_argument('--datasets', default=' '.join(OLD3))
    ap.add_argument('--methods', default=' '.join(METHODS))
    args=ap.parse_args()
    root=Path(args.root); pred=root/'predictions'; summ=root/'summary'; summ.mkdir(parents=True,exist_ok=True)
    models=args.models.split(); datasets=args.datasets.split(); methods=args.methods.split()
    rows=[]; missing=[]
    for m in models:
        for meth in methods:
            for ds in datasets:
                p=pred/m/meth/f'{ds}.jsonl'
                if not p.exists() or p.stat().st_size==0:
                    missing.append({'model_tag':m,'method':meth,'dataset':ds,'path':str(p)})
                    continue
                fp_path=Path('outputs/formal/predictions')/m/'fp'/f'{ds}.jsonl'
                fp_rows=read_jsonl(fp_path) if fp_path.exists() else None
                met=metric_file(p, fp_rows=fp_rows)
                met.update({'model_tag':m,'method':meth,'dataset':ds})
                rows.append(met)
    df=pd.DataFrame(rows)
    miss=pd.DataFrame(missing)
    df.to_csv(summ/'awq_oldcore_metrics.csv',index=False)
    miss.to_csv(summ/'awq_oldcore_missing.csv',index=False)

    expected=len(models)*len(methods)*len(datasets); actual=len(df); status='PASS' if actual==expected and len(missing)==0 else 'CHECK'
    inv=f"""# AWQ Old-Core Extension Inventory\n\n| block | expected | actual | missing | status |\n| --- | ---: | ---: | ---: | --- |\n| awq_oldcore_8models_4methods_3datasets | {expected} | {actual} | {len(missing)} | {status} |\n\n- Models: {len(models)} ({', '.join(models)})\n- Datasets: {len(datasets)} ({', '.join(datasets)})\n- AWQ methods: {len(methods)} ({', '.join(methods)})\n"""
    (summ/'awq_oldcore_inventory.md').write_text(inv,encoding='utf-8')

    report=[inv]
    if not df.empty:
        # metric ranking: low is better except accuracy/fp agreement.
        grouped=df.groupby('method').agg(
            n=('accuracy','count'),
            accuracy=('accuracy','mean'),
            ece=('ece','mean'),
            adaptive_ece=('adaptive_ece','mean'),
            nll=('nll','mean'),
            brier=('brier','mean'),
            fp_agreement=('fp_agreement','mean'),
            jsd_to_fp=('jsd_to_fp','mean'),
            margin_delta_to_fp=('margin_delta_to_fp','mean'),
        ).reset_index()
        grouped.to_csv(summ/'awq_oldcore_method_summary.csv',index=False)
        report.append('\n## Method Summary\n')
        report.append(grouped.to_markdown(index=False,floatfmt='.4f'))
        byds=df.groupby(['dataset','method']).agg(
            n=('accuracy','count'),accuracy=('accuracy','mean'),ece=('ece','mean'),nll=('nll','mean'),brier=('brier','mean'),fp_agreement=('fp_agreement','mean'),jsd_to_fp=('jsd_to_fp','mean')
        ).reset_index()
        byds.to_csv(summ/'awq_oldcore_by_dataset_method.csv',index=False)
        report.append('\n\n## By Dataset and Method\n')
        report.append(byds.to_markdown(index=False,floatfmt='.4f'))
        # top by final preservation rank
        tmp=df.copy()
        for col, asc in [('accuracy',False),('ece',True),('nll',True),('brier',True),('fp_agreement',False),('jsd_to_fp',True)]:
            if col in tmp.columns and tmp[col].notna().any():
                tmp[col+'_rank']=tmp.groupby(['model_tag','dataset'])[col].rank(ascending=asc,method='average')
        rank_cols=[c for c in tmp.columns if c.endswith('_rank')]
        if rank_cols:
            tmp['mean_rank']=tmp[rank_cols].mean(axis=1)
            rsum=tmp.groupby('method').agg(n=('mean_rank','count'),mean_rank=('mean_rank','mean'),top1_freq=('mean_rank',lambda s: float(np.mean(s<=1.5))),top2_freq=('mean_rank',lambda s: float(np.mean(s<=2.5)))).reset_index().sort_values('mean_rank')
            rsum.to_csv(summ/'awq_oldcore_rank_summary.csv',index=False)
            report.append('\n\n## Rank Summary\n')
            report.append(rsum.to_markdown(index=False,floatfmt='.4f'))
    (summ/'awq_oldcore_report.md').write_text('\n'.join(report),encoding='utf-8')
    print(inv)
    print(f'[saved] {summ}')

if __name__=='__main__':
    main()
