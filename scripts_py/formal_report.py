#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--metrics-csv',required=True); ap.add_argument('--boundary-csv',default=None); ap.add_argument('--squad2-csv',default=None); ap.add_argument('--out-md',required=True); args=ap.parse_args()
    lines=['# DPQ summary report','']
    if Path(args.metrics_csv).exists():
        df=pd.read_csv(args.metrics_csv); lines += [f'- Metric rows: {len(df)}','']
        if {'method','accuracy','ece','nll','brier'}.issubset(df.columns):
            tab=df.groupby('method')[['accuracy','ece','nll','brier']].mean(numeric_only=True).reset_index().sort_values('accuracy',ascending=False)
            lines += ['## Metric means by method','',tab.head(30).to_markdown(index=False),'']
    if args.boundary_csv and Path(args.boundary_csv).exists():
        b=pd.read_csv(args.boundary_csv); lines += [f'- Boundary rows: {len(b)}','']
        if {'method','fp_agreement','mean_jsd_to_fp'}.issubset(b.columns):
            tab=b.groupby('method')[['fp_agreement','mean_jsd_to_fp']].mean(numeric_only=True).reset_index().sort_values('fp_agreement',ascending=False)
            lines += ['## FP-behavior means by method','',tab.head(30).to_markdown(index=False),'']
    out=Path(args.out_md); out.parent.mkdir(parents=True,exist_ok=True); out.write_text('\n'.join(lines),encoding='utf-8')
    print(f'[saved_report] {out}')
if __name__=='__main__': main()
