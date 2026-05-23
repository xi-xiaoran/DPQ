#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, math, os, random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dpq.io import read_jsonl
from dpq.modeling import load_model_and_tokenizer
from softprompt_postcalib_mc import (
    split_is_calib,
    rows_to_batch,
    score_options_softprompt,
    install_marlin_fp16_guard,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tensor_norm(t: torch.Tensor | None) -> float:
    if t is None:
        return float('nan')
    return float(t.detach().float().norm().cpu().item())


def main() -> None:
    ap = argparse.ArgumentParser(description='Sanity check whether soft prompt receives useful gradients through a quantized model.')
    ap.add_argument('--model-id', required=True)
    ap.add_argument('--load-mode', choices=['fp','bnb4','gptq','awq'], default='gptq')
    ap.add_argument('--dataset-name', required=True)
    ap.add_argument('--eval-file', required=True)
    ap.add_argument('--calib-frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--soft-len', type=int, default=8)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--max-length', type=int, default=1536)
    ap.add_argument('--max-calib-examples', type=int, default=8)
    ap.add_argument('--steps', type=int, default=3)
    args = ap.parse_args()

    seed_everything(args.seed)
    rows = read_jsonl(args.eval_file)
    calib = [r for r in rows if split_is_calib(str(r.get('id')), args.calib_frac, args.seed)]
    if args.max_calib_examples and len(calib) > args.max_calib_examples:
        calib = calib[:args.max_calib_examples]
    if not calib:
        raise RuntimeError('No calibration rows found for sanity check.')

    print(json.dumps({'event':'grad_sanity_start','model_id':args.model_id,'load_mode':args.load_mode,'dataset':args.dataset_name,'calib_n':len(calib),'steps':args.steps}, ensure_ascii=False))
    # If a local checkpoint path was intended but is missing, fail with a clear message instead of
    # letting Transformers reinterpret the path as a Hub repo id.
    looks_like_local = args.model_id.startswith('/') or args.model_id.startswith('./') or args.model_id.startswith('outputs/') or args.model_id.startswith('data/')
    if looks_like_local and not Path(args.model_id).exists():
        raise FileNotFoundError(f'Local model path does not exist: {args.model_id}. Rebuild the quantized checkpoint before running gradient sanity.')
    loaded = load_model_and_tokenizer(args.model_id, args.load_mode)
    model, tokenizer = loaded.model, loaded.tokenizer
    if hasattr(model, 'config'):
        model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    if args.load_mode == 'gptq':
        install_marlin_fp16_guard(model)
    model.eval()

    emb = model.get_input_embeddings()
    device = next(model.parameters()).device
    with torch.no_grad():
        base_vec = emb.weight.detach().float().mean(dim=0)
        noise = 0.01 * torch.randn(args.soft_len, base_vec.numel(), device=base_vec.device)
        soft_prompt = (base_vec.unsqueeze(0).repeat(args.soft_len, 1) + noise).to(device)
    soft_prompt = torch.nn.Parameter(soft_prompt)
    init = soft_prompt.detach().clone()
    opt = torch.optim.AdamW([soft_prompt], lr=args.lr, weight_decay=0.0)

    logs = []
    for step in range(args.steps):
        batch = calib[step % len(calib): (step % len(calib)) + 1]
        prompts, opts, y = rows_to_batch(batch)
        y = y.to(device)
        opt.zero_grad(set_to_none=True)
        scores = score_options_softprompt(model, tokenizer, soft_prompt, prompts, opts, batch_size=args.batch_size, max_length=args.max_length)
        loss = torch.nn.functional.cross_entropy(scores, y)
        loss.backward()
        grad_norm = tensor_norm(soft_prompt.grad)
        before = soft_prompt.detach().clone()
        torch.nn.utils.clip_grad_norm_([soft_prompt], 5.0)
        opt.step()
        step_delta = float((soft_prompt.detach() - before).float().norm().cpu().item())
        total_delta = float((soft_prompt.detach() - init).float().norm().cpu().item())
        rec = {'step': step+1, 'loss': float(loss.detach().cpu().item()), 'grad_norm': grad_norm, 'step_delta_norm': step_delta, 'total_delta_norm': total_delta, 'scores_shape': list(scores.shape)}
        logs.append(rec)
        print(json.dumps({'event':'grad_sanity_step', **rec}, ensure_ascii=False))

    grad_vals = [x['grad_norm'] for x in logs if math.isfinite(x['grad_norm'])]
    final_delta = logs[-1]['total_delta_norm'] if logs else 0.0
    status = 'PASS' if grad_vals and max(grad_vals) > 1e-8 and final_delta > 1e-8 else 'FAIL_NO_EFFECTIVE_GRADIENT'
    print(json.dumps({'event':'grad_sanity_done','status':status,'max_grad_norm':max(grad_vals) if grad_vals else None,'final_delta_norm':final_delta,'loss_values':[x['loss'] for x in logs]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
