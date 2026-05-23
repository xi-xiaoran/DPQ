#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np, pandas as pd
from dpq.io import read_jsonl, write_jsonl
from dpq.modeling import scores_to_probs

def nll(scores, gold, temp):
    vals=[]
    for s,g in zip(scores,gold):
        p=scores_to_probs([x/temp for x in s]); vals.append(-np.log(max(p[int(g)],1e-12)) if 0<=int(g)<len(p) else np.nan)
    return float(np.nanmean(vals))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pred-dir',required=True); ap.add_argument('--out-pred-dir',required=True); ap.add_argument('--out-meta',required=True); ap.add_argument('--calib-frac',type=float,default=0.2); ap.add_argument('--seed',type=int,default=4242); args=ap.parse_args()
    meta=[]; rng=random.Random(args.seed)
    for p in sorted(Path(args.pred_dir).glob('*/*/*.jsonl')):
        rows=read_jsonl(p); rel=p.relative_to(args.pred_dir); scores=[r.get('scores') or [] for r in rows]; gold=[int(r.get('gold_idx',r.get('label',-1))) for r in rows]
        idx=list(range(len(rows))); rng.shuffle(idx); k=max(1,int(len(idx)*args.calib_frac)); cal=idx[:k]
        temps=np.exp(np.linspace(np.log(0.25),np.log(4.0),31)); best=min(temps,key=lambda t:nll([scores[i] for i in cal],[gold[i] for i in cal],float(t)))
        outrows=[]
        for r,s,g in zip(rows,scores,gold):
            nr=dict(r); nr['method']=str(r.get('method',rel.parts[1]))+'_tempscaled'; nr['temperature']=float(best); pr=scores_to_probs([x/float(best) for x in s]); nr['probs']=pr; nr['pred_idx']=int(np.argmax(pr)); nr['pred']=nr['pred_idx']; nr['confidence']=float(max(pr)); nr['correct']=bool(nr['pred_idx']==g); outrows.append(nr)
        out=Path(args.out_pred_dir)/rel.parts[0]/(rel.parts[1]+'_tempscaled')/rel.name; write_jsonl(out,outrows)
        meta.append({'model_tag':rel.parts[0],'base_method':rel.parts[1],'dataset':p.stem,'temperature':float(best),'n':len(rows)})
    Path(args.out_meta).parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(meta).to_csv(args.out_meta,index=False); print(f'[saved_temperature_scaled] {args.out_pred_dir}')
if __name__=='__main__': main()
