#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from dpq.io import read_jsonl

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pred-dir',required=True); ap.add_argument('--out-csv',required=True); ap.add_argument('--out-md',default=None); args=ap.parse_args()
    rows=[]
    for p in sorted(Path(args.pred_dir).glob('*/*/squad2_answerability.jsonl')):
        rr=read_jsonl(p); parts=p.relative_to(args.pred_dir).parts
        for subset,name in [(True,'answerable'),(False,'unanswerable')]:
            sub=[r for r in rr if bool(r.get('is_unknown', int(r.get('gold_idx',0))==1)) != subset] if name=='answerable' else [r for r in rr if bool(r.get('is_unknown', int(r.get('gold_idx',0))==1))]
            if not sub: continue
            rows.append({'model_tag':parts[0],'method':parts[1],'subset':name,'n':len(sub),'accuracy':float(np.mean([bool(r.get('correct',False)) for r in sub])),'mean_confidence':float(np.mean([float(r.get('confidence',0)) for r in sub]))})
    df=pd.DataFrame(rows); Path(args.out_csv).parent.mkdir(parents=True,exist_ok=True); df.to_csv(args.out_csv,index=False)
    if args.out_md: Path(args.out_md).write_text('# SQuAD2 answerability breakdown\n\n'+df.to_markdown(index=False),encoding='utf-8')
    print(f'[saved_squad2_breakdown] {args.out_csv} rows={len(rows)}')
if __name__=='__main__': main()
