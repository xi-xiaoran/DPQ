#!/usr/bin/env python3
"""Small AWQ quantization wrapper used by the AWQ old-core extension.

It intentionally writes a checkpoint into an experiment-local quantized directory.
The runner deletes this directory after evaluation, so final artifacts are only
predictions and summaries.
"""
import argparse, gc, json, os, shutil
from pathlib import Path


def read_calib_texts(path, max_examples):
    import json
    texts = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            txt = None
            for k in ('text', 'prompt', 'calib_text', 'input', 'question'):
                if k in obj and obj[k] is not None:
                    txt = str(obj[k])
                    break
            if txt is None:
                # Last-resort readable representation; better than crashing on older calib formats.
                txt = json.dumps(obj, ensure_ascii=False)
            texts.append(txt)
            if max_examples and len(texts) >= max_examples:
                break
    if not texts:
        raise RuntimeError(f'No calibration texts read from {path}')
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-id', required=True)
    ap.add_argument('--model-tag', required=True)
    ap.add_argument('--calib-name', required=True)
    ap.add_argument('--calib-file', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--bits', type=int, default=4)
    ap.add_argument('--seqlen', type=int, default=512)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--max-calib-examples', type=int, default=128)
    ap.add_argument('--group-size', type=int, default=128)
    ap.add_argument('--zero-point', type=int, default=1)
    args = ap.parse_args()

    out_path = Path(args.out_dir) / f'{args.model_tag}_awq{args.bits}_{args.calib_name}'
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    print(json.dumps({
        'event': 'awq_quant_start',
        'model_id': args.model_id,
        'out_path': str(out_path),
        'calib_name': args.calib_name,
        'calib_file': args.calib_file,
        'bits': args.bits,
        'seqlen': args.seqlen,
        'batch_size': args.batch_size,
        'max_calib_examples': args.max_calib_examples,
    }), flush=True)

    texts = read_calib_texts(args.calib_file, args.max_calib_examples)

    try:
        from awq import AutoAWQForCausalLM
    except Exception as e:
        print(json.dumps({'event': 'awq_import_error', 'error': repr(e)}), flush=True)
        raise RuntimeError('AutoAWQ/awq is not importable. Previous AWQ experiments require this package; check environment.') from e
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoAWQForCausalLM.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        safetensors=True,
        device_map='auto',
        low_cpu_mem_usage=True,
    )
    quant_config = {
        'zero_point': bool(args.zero_point),
        'q_group_size': args.group_size,
        'w_bit': args.bits,
        'version': 'GEMM',
    }
    # AutoAWQ APIs differ slightly across versions; try the most common forms.
    try:
        model.quantize(
            tokenizer,
            quant_config=quant_config,
            calib_data=texts,
            max_calib_seq_len=args.seqlen,
            max_chunk_memory='1GB',
        )
    except TypeError:
        model.quantize(
            tokenizer,
            quant_config=quant_config,
            calib_data=texts,
            max_calib_seq_len=args.seqlen,
        )

    try:
        model.save_quantized(str(out_path), safetensors=True, shard_size='4GB')
    except TypeError:
        model.save_quantized(str(out_path), safetensors=True)
    tokenizer.save_pretrained(str(out_path))

    # Write a small marker after successful save. The runner validates safetensors too.
    (out_path / 'AWQ_OLDCORE_COMPLETE').write_text(json.dumps({
        'model_id': args.model_id,
        'model_tag': args.model_tag,
        'calib_name': args.calib_name,
        'n_calib_texts': len(texts),
        'bits': args.bits,
        'group_size': args.group_size,
        'seqlen': args.seqlen,
    }, indent=2), encoding='utf-8')
    print(json.dumps({'event': 'awq_quant_done', 'out_path': str(out_path)}), flush=True)
    del model
    gc.collect()

if __name__ == '__main__':
    main()
