#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, shutil
from pathlib import Path
from dpq.io import read_jsonl

def calib_texts(path, max_n):
    rows=read_jsonl(path)
    texts=[]
    for r in rows[:max_n if max_n else None]:
        texts.append(str(r.get('text') or r.get('prompt') or r.get('calibration_text') or r.get('input') or ''))
    return [t for t in texts if t.strip()]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model-id',required=True); ap.add_argument('--model-tag',required=True)
    ap.add_argument('--calib-name',required=True); ap.add_argument('--calib-file',required=True)
    ap.add_argument('--out-dir',required=True); ap.add_argument('--bits',type=int,default=4)
    ap.add_argument('--seqlen',type=int,default=512); ap.add_argument('--batch-size',type=int,default=1)
    ap.add_argument('--max-calib-examples',type=int,default=128); ap.add_argument('--desc-act',action='store_true')
    args=ap.parse_args()
    qdir=Path(args.out_dir)/f'{args.model_tag}_gptq{args.bits}_{args.calib_name}'
    qdir.mkdir(parents=True,exist_ok=True)
    if (qdir/'config.json').exists():
        print(f'[reuse_quantized] {qdir}'); return
    from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig
    texts=calib_texts(args.calib_file,args.max_calib_examples)
    if not texts: raise RuntimeError(f'No calibration texts from {args.calib_file}')
    tok=AutoTokenizer.from_pretrained(args.model_id,trust_remote_code=True,use_fast=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    qconf=GPTQConfig(bits=args.bits, dataset=texts, tokenizer=tok, model_seqlen=args.seqlen, batch_size=args.batch_size, desc_act=args.desc_act)
    model=AutoModelForCausalLM.from_pretrained(args.model_id, device_map='auto', trust_remote_code=True, quantization_config=qconf)
    try:
        model.save_pretrained(qdir, safe_serialization=True)
    except Exception as e:
        print(f'[warn] safe_serialization save failed: {e}; retrying safe_serialization=False')
        model.save_pretrained(qdir, safe_serialization=False)
    tok.save_pretrained(qdir)
    (qdir/'dpq_quant_meta.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
    print(f'[quantized_done] {qdir}')
if __name__=='__main__': main()
