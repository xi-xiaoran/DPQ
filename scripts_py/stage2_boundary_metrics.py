#!/usr/bin/env python3
from __future__ import annotations
import argparse, math
from pathlib import Path
import numpy as np, pandas as pd
from dpq.io import read_jsonl
from dpq.metrics import js_divergence

def idx(r):
    return str(r.get('id'))

def pred_idx(r):
    return int(r.get('pred_idx', r.get('pred', -1)))

def margin(p):
    vals=sorted([float(x) for x in p], reverse=True)
    return vals[0]-vals[1] if len(vals)>=2 else float('nan')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pred-dir',required=True); ap.add_argument('--out-csv',required=True); ap.add_argument('--out-md',default=None)
    args=ap.parse_args()
    root=Path(args.pred_dir); rows=[]
    for fp_file in sorted(root.glob('*/fp/*.jsonl')):
        model=fp_file.parts[-3]; dataset=fp_file.stem; fp=read_jsonl(fp_file); fmap={idx(r):r for r in fp}
        for f in sorted((root/model).glob(f'*/{dataset}.jsonl')):
            method=f.parts[-2]; rr=read_jsonl(f)
            pairs=[(fmap.get(idx(r)),r) for r in rr if idx(r) in fmap]
            pairs=[x for x in pairs if x[0] is not None]
            if not pairs: continue
            agree=[pred_idx(a)==pred_idx(b) for a,b in pairs]
            jsd=[js_divergence(a.get('probs') or [], b.get('probs') or []) for a,b in pairs]
            conf=[abs(float(a.get('confidence',0))-float(b.get('confidence',0))) for a,b in pairs]
            marg=[abs(margin(a.get('probs') or [])-margin(b.get('probs') or [])) for a,b in pairs]
            rows.append({'model_tag':model,'dataset':dataset,'method':method,'n':len(pairs),'fp_agreement':float(np.mean(agree)),'mean_jsd_to_fp':float(np.nanmean(jsd)),'mean_abs_confidence_delta':float(np.nanmean(conf)),'mean_abs_margin_delta':float(np.nanmean(marg))})
    out=Path(args.out_csv); out.parent.mkdir(parents=True,exist_ok=True); df=pd.DataFrame(rows); df.to_csv(out,index=False)
    if args.out_md:
        Path(args.out_md).write_text('# Boundary / FP-behavior metrics\n\n'+df.head(100).to_markdown(index=False),encoding='utf-8')
    print(f'[saved_boundary_metrics] {out} rows={len(rows)}')
if __name__=='__main__': main()
