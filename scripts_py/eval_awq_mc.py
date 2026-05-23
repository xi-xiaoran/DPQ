#!/usr/bin/env python3
import argparse, json, math, os
from pathlib import Path

import numpy as np


def iter_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def get_prompt(obj):
    for k in ('prompt', 'input', 'question', 'query'):
        if k in obj and obj[k] is not None:
            return str(obj[k])
    # Normalize common QA format.
    if 'context' in obj and 'question' in obj:
        return f"{obj['context']}\n\nQuestion: {obj['question']}"
    raise KeyError(f'No prompt-like field in keys={list(obj.keys())[:20]}')


def get_options(obj):
    for k in ('options', 'option_texts', 'choices', 'answer_choices', 'candidates'):
        if k in obj and obj[k] is not None:
            opts = obj[k]
            if isinstance(opts, dict):
                # Preserve sorted label order when possible.
                return [str(opts[x]) for x in sorted(opts.keys())]
            return [str(x) for x in opts]
    # Bool format fallback.
    if 'label' in obj and isinstance(obj.get('label'), bool):
        return ['false', 'true']
    raise KeyError(f'No options-like field in keys={list(obj.keys())[:20]}')


def get_label(obj, options):
    for k in ('label', 'gold_idx', 'answer_idx', 'gold', 'target', 'correct_idx', 'correct_index'):
        if k in obj:
            y = obj[k]
            if isinstance(y, bool):
                return int(y)
            if isinstance(y, int):
                return y
            if isinstance(y, str):
                ys = y.strip()
                if ys.isdigit():
                    return int(ys)
                letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
                if len(ys) == 1 and ys.upper() in letters:
                    idx = letters.index(ys.upper())
                    if idx < len(options):
                        return idx
                # match text
                for i, opt in enumerate(options):
                    if ys == opt or ys.lower() == opt.lower():
                        return i
    if 'answer' in obj:
        ans = str(obj['answer']).strip()
        for i, opt in enumerate(options):
            if ans == opt or ans.lower() == opt.lower():
                return i
    raise KeyError(f'No label-like field in keys={list(obj.keys())[:20]}')


def softmax_rows(scores):
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    out = []
    for row in arr:
        m = np.max(row)
        e = np.exp(row - m)
        out.append(e / max(e.sum(), 1e-12))
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-id', required=True)
    ap.add_argument('--model-tag', required=True)
    ap.add_argument('--load-mode', default='awq')
    ap.add_argument('--method', required=True)
    ap.add_argument('--dataset-name', required=True)
    ap.add_argument('--eval-file', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--max-length', type=int, default=2048)
    ap.add_argument('--max-examples', type=int, default=0)
    ap.add_argument('--skip-existing', action='store_true')
    args = ap.parse_args()

    out_path = Path(args.out_dir) / args.model_tag / args.method / f'{args.dataset_name}.jsonl'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.skip_existing and out_path.exists() and out_path.stat().st_size > 0:
        print(f'[skip_existing_awq_eval] {out_path}', flush=True)
        return

    rows = []
    for obj in iter_jsonl(args.eval_file):
        opts = get_options(obj)
        prompt = get_prompt(obj)
        label = get_label(obj, opts)
        rows.append((obj, prompt, opts, label))
        if args.max_examples and len(rows) >= args.max_examples:
            break
    if not rows:
        raise RuntimeError(f'No rows from {args.eval_file}')

    from dpq.modeling import load_model_and_tokenizer, score_options
    loaded = load_model_and_tokenizer(args.model_id, args.load_mode)
    if isinstance(loaded, tuple):
        model, tokenizer = loaded[:2]
    elif isinstance(loaded, dict):
        model, tokenizer = loaded['model'], loaded['tokenizer']
    else:
        model, tokenizer = loaded.model, loaded.tokenizer

    prompts = [r[1] for r in rows]
    options = [r[2] for r in rows]
    scores = score_options(model, tokenizer, prompts, options, batch_size=args.batch_size, max_length=args.max_length)

    # score_options may return ragged list or ndarray. Handle both.
    out_rows = []
    if isinstance(scores, np.ndarray) and scores.dtype != object and scores.ndim == 2:
        score_list = [scores[i, :len(rows[i][2])].tolist() for i in range(len(rows))]
    else:
        score_list = [np.asarray(s, dtype=float).tolist() for s in scores]

    for (obj, prompt, opts, label), sc in zip(rows, score_list):
        p = softmax_rows(sc)[0].astype(float)
        pred = int(np.argmax(p))
        rec = dict(obj)
        rec.update({
            'id': obj.get('id', obj.get('uid', len(out_rows))),
            'model_tag': args.model_tag,
            'method': args.method,
            'dataset': args.dataset_name,
            'options': opts,
            'label': int(label),
            'scores': [float(x) for x in sc],
            'probs': [float(x) for x in p],
            'pred': pred,
            'confidence': float(np.max(p)),
            'correct': bool(pred == int(label)),
        })
        out_rows.append(rec)

    tmp = out_path.with_suffix('.jsonl.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        for rec in out_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    os.replace(tmp, out_path)
    meta = {
        'model_tag': args.model_tag,
        'method': args.method,
        'dataset': args.dataset_name,
        'n': len(out_rows),
        'model_id': args.model_id,
        'load_mode': args.load_mode,
    }
    out_path.with_suffix('.meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'[saved_awq_eval] {out_path} rows={len(out_rows)}', flush=True)

if __name__ == '__main__':
    main()
