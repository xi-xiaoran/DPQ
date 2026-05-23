#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import numpy as np
from dpq.io import write_jsonl
from dpq.metrics import entropy
from dpq.modeling import load_model_and_tokenizer, score_options, scores_to_probs

def iter_jsonl(path):
    with open(path,'r',encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def get_prompt(o):
    if o.get('prompt') is not None: return str(o['prompt'])
    if 'context' in o and 'question' in o: return f"Passage: {o['context']}\nQuestion: {o['question']}\nAnswer:"
    if 'question' in o: return str(o['question'])
    raise KeyError(f'No prompt in keys={list(o)[:20]}')

def get_options(o):
    for k in ['options','option_texts','choices','answer_choices','candidates']:
        if o.get(k) is not None:
            opts=o[k]
            if isinstance(opts,dict): return [str(opts[x]) for x in sorted(opts.keys())]
            return [str(x) for x in opts]
    raise KeyError(f'No options in keys={list(o)[:20]}')

def get_gold(o, opts):
    for k in ['gold_idx','label','answer_idx','gold','target','correct_idx','correct_index']:
        if k in o:
            y=o[k]
            if isinstance(y,bool): return int(y)
            if isinstance(y,int): return y
            ys=str(y).strip()
            if ys.lstrip('-').isdigit(): return int(ys)
            if len(ys)==1 and ys.upper() in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ': return 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.index(ys.upper())
            for i,opt in enumerate(opts):
                if ys==opt or ys.lower()==opt.lower(): return i
    return -1

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model-id',required=True); ap.add_argument('--model-tag',required=True)
    ap.add_argument('--load-mode',default='fp'); ap.add_argument('--method-name',required=True)
    ap.add_argument('--dataset-name',required=True); ap.add_argument('--eval-file',required=True)
    ap.add_argument('--out-dir',required=True); ap.add_argument('--batch-size',type=int,default=1)
    ap.add_argument('--max-length',type=int,default=2048); ap.add_argument('--max-examples',type=int,default=0)
    ap.add_argument('--skip-existing',action='store_true'); ap.add_argument('--no-length-normalize',action='store_true')
    args=ap.parse_args()
    out=Path(args.out_dir)/args.model_tag/args.method_name/f'{args.dataset_name}.jsonl'
    if args.skip_existing and out.exists() and out.stat().st_size>0:
        print(f'[skip_existing_eval] {out}'); return
    rows=[]
    for obj in iter_jsonl(args.eval_file):
        opts=get_options(obj); gold=get_gold(obj,opts); prompt=get_prompt(obj)
        rows.append((obj,prompt,opts,gold))
        if args.max_examples and len(rows)>=args.max_examples: break
    if not rows: raise RuntimeError(f'No rows read from {args.eval_file}')
    model,tok=load_model_and_tokenizer(args.model_id,args.load_mode)
    scores=score_options(model,tok,[r[1] for r in rows],[r[2] for r in rows],batch_size=args.batch_size,max_length=args.max_length,length_normalize=not args.no_length_normalize)
    out_rows=[]
    for idx,((obj,prompt,opts,gold),sc) in enumerate(zip(rows,scores)):
        p=scores_to_probs(sc); pred=int(np.argmax(p)) if p else -1
        rec=dict(obj)
        rec.update({'id':obj.get('id',obj.get('uid',idx)),'model_tag':args.model_tag,'method':args.method_name,'dataset':args.dataset_name,'prompt':prompt,'options':opts,'option_texts':opts,'gold_idx':int(gold),'label':int(gold),'scores':[float(x) for x in sc],'probs':[float(x) for x in p],'pred_idx':pred,'pred':pred,'correct':bool(pred==int(gold)),'confidence':float(max(p)) if p else float('nan'),'entropy':entropy(p),'is_unknown':bool(obj.get('is_unknown', int(gold)==1 and 'squad' in args.dataset_name.lower()))})
        out_rows.append(rec)
    write_jsonl(out,out_rows)
    out.with_suffix('.meta.json').write_text(json.dumps(vars(args)|{'n':len(out_rows)},indent=2),encoding='utf-8')
    print(f'[saved_eval] {out} rows={len(out_rows)}')
if __name__=='__main__': main()
