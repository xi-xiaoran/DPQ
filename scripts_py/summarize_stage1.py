#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import pandas as pd
from dpq.io import read_jsonl
from dpq.metrics import summarize_predictions

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pred-dir',required=True); ap.add_argument('--out-csv',required=True)
    args=ap.parse_args()
    rows=[]
    for p in sorted(Path(args.pred_dir).glob('*/*/*.jsonl')):
        rr=read_jsonl(p)
        if not rr: continue
        s=summarize_predictions(rr)
        parts=p.relative_to(args.pred_dir).parts
        s.update({'model_tag':parts[0],'method':parts[1],'dataset':p.stem,'path':str(p)})
        rows.append(s)
    out=Path(args.out_csv); out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out,index=False)
    print(f'[saved_metrics] {out} rows={len(rows)}')
if __name__=='__main__': main()
