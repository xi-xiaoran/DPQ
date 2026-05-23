#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from dpq.io import read_jsonl, write_jsonl, ensure_dir, safe_name
from dpq.metrics import entropy
from dpq.modeling import load_model_and_tokenizer


def split_is_calib(row_id: str, frac: float, seed: int) -> bool:
    h = hashlib.md5(f'{seed}:{row_id}'.encode('utf-8')).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF) < frac


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.nan_to_num(x, nan=-1e9, neginf=-1e9, posinf=1e9)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-12, None)


def option_margin(probs: list[float] | np.ndarray) -> float:
    vals = sorted([float(v) for v in probs], reverse=True)
    if len(vals) < 2:
        return float('nan')
    return vals[0] - vals[1]




def install_marlin_fp16_guard(model) -> None:
    """Install dtype guards for GPTQModel + soft-prompt training.

    The GPTQModel/Marlin path is strict about activation dtypes: Marlin GEMM
    expects fp16 activations, while some non-quantized heads in Qwen/Llama can
    keep bf16 weights. A continuous soft prompt introduces ``inputs_embeds`` and
    can make PyTorch promote intermediate tensors to fp32. We avoid repeated
    dtype failures with two targeted hooks:

    * Marlin-style quantized linear modules receive fp16 inputs.
    * Ordinary ``torch.nn.Linear`` modules, especially ``lm_head``, receive inputs
      matching their own floating-point weight dtype, e.g. bf16 for Qwen heads.

    This does not change quantized integer weights. The cast remains inside the
    forward graph, so gradients still propagate to the fp32 soft-prompt
    parameter.
    """
    if not torch.cuda.is_available():
        return

    # GPTQ models often forbid model.to(dtype=...). Keep this best-effort only;
    # hooks below are the actual robust fix.
    try:
        model.to(dtype=torch.float16)
        print(json.dumps({'event': 'model_to_fp16_for_marlin'}, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({'event': 'model_to_fp16_warning', 'error': repr(exc)}, ensure_ascii=False))

    def _cast_first_tensor(args, dtype):
        if not args:
            return args
        x = args[0]
        if torch.is_tensor(x) and x.is_floating_point() and x.dtype != dtype:
            return (x.to(dtype),) + tuple(args[1:])
        return args

    def _marlin_pre_hook(module, args):  # noqa: ANN001
        return _cast_first_tensor(args, torch.float16)

    def _linear_pre_hook(module, args):  # noqa: ANN001
        weight = getattr(module, 'weight', None)
        if torch.is_tensor(weight) and weight.is_floating_point():
            return _cast_first_tensor(args, weight.dtype)
        return args

    n_marlin = 0
    n_linear = 0
    for module in model.modules():
        name = module.__class__.__name__.lower()
        mod = module.__class__.__module__.lower()
        if 'marlin' in name or 'marlin' in mod:
            module.register_forward_pre_hook(_marlin_pre_hook)
            n_marlin += 1
        elif isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(_linear_pre_hook)
            n_linear += 1
    print(json.dumps({
        'event': 'dtype_pre_hooks_installed',
        'marlin_modules': n_marlin,
        'ordinary_linear_modules': n_linear,
    }, ensure_ascii=False))


def get_forward_input_dtype(model, default: torch.dtype = torch.float16) -> torch.dtype:
    """Best-effort dtype for constructing ``inputs_embeds``.

    Marlin quantized layers want fp16 activations. For non-GPTQ or CPU paths we
    fall back to the input embedding dtype.
    """
    if torch.cuda.is_available():
        return torch.float16
    try:
        return model.get_input_embeddings().weight.dtype
    except Exception:  # noqa: BLE001
        return default


def score_options_softprompt(
    model,
    tokenizer,
    soft_prompt: torch.Tensor,
    prompts: list[str],
    options: list[list[str]],
    batch_size: int = 1,
    max_length: int = 2048,
    length_normalize: bool = True,
) -> torch.Tensor:
    """Differentiable option scorer with a continuous prefix.

    The scorer mirrors the project's teacher-forced option scoring, except that a
    trainable embedding prefix is prepended to each prompt+option sequence. Model
    weights remain frozen; gradients flow only through ``soft_prompt``.
    """
    device = soft_prompt.device
    flat_texts, prompt_lens, owner, opt_lens = [], [], [], []
    num_opts = None
    for i, (prompt, opts) in enumerate(zip(prompts, options)):
        if num_opts is None:
            num_opts = len(opts)
        elif len(opts) != num_opts:
            raise ValueError('softprompt scorer requires fixed number of options within a batch')
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        for opt in opts:
            opt_ids = tokenizer(opt, add_special_tokens=False).input_ids
            flat_texts.append(prompt + opt)
            prompt_lens.append(len(prompt_ids))
            owner.append(i)
            opt_lens.append(max(1, len(opt_ids)))

    scores_flat: list[torch.Tensor] = []
    emb_layer = model.get_input_embeddings()
    prefix_len = int(soft_prompt.shape[0])
    for start in range(0, len(flat_texts), batch_size):
        end = min(start + batch_size, len(flat_texts))
        enc = tokenizer(
            flat_texts[start:end],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        input_ids = enc['input_ids'].to(device)
        attn = enc['attention_mask'].to(device)
        tok_emb = emb_layer(input_ids)
        # GPTQModel Marlin kernels require fp16 inputs.  A trainable soft prompt
        # is naturally kept as an fp32 Parameter for optimizer stability; if we
        # concatenate it with fp16 token embeddings without casting, PyTorch
        # promotes the whole inputs_embeds tensor to fp32 and Marlin fails with
        # `gpt_marlin_gemm_fp16 only supports float16`.  Cast the forward copy
        # of the prefix (and token embeddings defensively) to the model-input
        # dtype while keeping the underlying Parameter trainable in fp32.
        forward_dtype = get_forward_input_dtype(model, tok_emb.dtype)
        tok_emb = tok_emb.to(forward_dtype)
        prefix = soft_prompt.to(forward_dtype).unsqueeze(0).expand(input_ids.shape[0], -1, -1)
        inputs_embeds = torch.cat([prefix, tok_emb], dim=1).contiguous()
        prefix_mask = torch.ones((input_ids.shape[0], prefix_len), dtype=attn.dtype, device=device)
        attention_mask = torch.cat([prefix_mask, attn], dim=1)
        out = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)
        logits = out.logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        lengths = attn.sum(dim=1).tolist()
        total_len = input_ids.shape[1]
        for bi in range(end - start):
            gi = start + bi
            pad_len = total_len - int(lengths[bi])
            p_len = prompt_lens[gi]
            cand_start_tok = max(0, pad_len + p_len)
            cand_end_tok = total_len
            if cand_start_tok >= cand_end_tok:
                cand_start_tok = max(0, cand_end_tok - opt_lens[gi])
            vals = []
            for tok_idx in range(cand_start_tok, cand_end_tok):
                pos = prefix_len + tok_idx - 1
                if pos < 0 or pos >= logp.shape[1]:
                    continue
                token_id = input_ids[bi, tok_idx]
                vals.append(logp[bi, pos, token_id])
            if not vals:
                score = torch.tensor(-1e9, dtype=torch.float32, device=device)
            else:
                v = torch.stack(vals)
                score = v.mean() if length_normalize else v.sum()
            scores_flat.append(score)
    scores = torch.stack(scores_flat).view(len(prompts), int(num_opts))
    return scores


def rows_to_batch(rows: list[dict[str, Any]]) -> tuple[list[str], list[list[str]], torch.Tensor]:
    prompts = [r['prompt'] for r in rows]
    opts = [r['options'] for r in rows]
    y = torch.tensor([int(r['gold_idx']) for r in rows], dtype=torch.long)
    return prompts, opts, y


def apply_output_rows(rows: list[dict[str, Any]], scores_np: np.ndarray, method_name: str, base_method: str) -> list[dict[str, Any]]:
    probs_np = softmax_np(scores_np)
    outs = []
    for r, scores, probs in zip(rows, scores_np, probs_np):
        pred_idx = int(np.argmax(probs))
        gold_idx = int(r.get('gold_idx', -1))
        rr = dict(r)
        rr['scores'] = [float(x) for x in scores]
        rr['probs'] = [float(x) for x in probs]
        rr['pred_idx'] = pred_idx
        rr['correct'] = bool(pred_idx == gold_idx)
        rr['confidence'] = float(probs[pred_idx])
        rr['entropy'] = entropy(probs.tolist())
        rr['margin'] = option_margin(probs)
        rr['method'] = method_name
        rr['posthoc_calibrated'] = True
        rr['posthoc_family'] = 'soft_prompt'
        rr['posthoc_base_method'] = base_method
        outs.append(rr)
    return outs



def cross_entropy_scores(scores: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(scores, y)


def batch_loss_no_grad(model, tokenizer, soft_prompt: torch.Tensor, batch: list[dict[str, Any]], device, max_length: int) -> float:
    prompts, opts, y = rows_to_batch(batch)
    y = y.to(device)
    with torch.no_grad():
        scores = score_options_softprompt(model, tokenizer, soft_prompt, prompts, opts, batch_size=1, max_length=max_length)
        loss = torch.nn.functional.cross_entropy(scores, y)
    return float(loss.detach().cpu().item())


def train_softprompt_zeroth_order(
    model,
    tokenizer,
    soft_prompt: torch.nn.Parameter,
    calib: list[dict[str, Any]],
    device,
    train_steps: int,
    lr: float,
    sigma: float,
    n_directions: int,
    batch_size: int,
    max_length: int,
    seed: int,
) -> list[float]:
    """Autograd-free soft-prompt optimization using antithetic SPSA.

    GPTQ/Marlin kernels used for inference often do not provide a usable
    autograd kernel for the quantized matmul. Backprop can therefore report zero
    gradient to the soft prompt even when the forward pass works. This optimizer
    treats the quantized model as a black-box scorer and estimates a gradient of
    the calibration loss with antithetic perturbations of the continuous prefix.
    It is slower than normal backprop but robust to non-differentiable quantized
    kernels and is appropriate for this small representative post-calibration
    experiment.
    """
    rng = np.random.default_rng(seed)
    theta = soft_prompt.data
    # Adam state for the estimated gradient.
    m = torch.zeros_like(theta)
    v = torch.zeros_like(theta)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    loss_history: list[float] = []
    n = len(calib)
    dim_sqrt = math.sqrt(float(theta.numel()))
    n_directions = max(1, int(n_directions))
    sigma = float(sigma)
    for step in range(train_steps):
        if batch_size >= n:
            idx = np.arange(n)
        else:
            idx = rng.choice(n, size=max(1, batch_size), replace=False)
        batch = [calib[int(i)] for i in idx]
        base_loss = batch_loss_no_grad(model, tokenizer, theta, batch, device, max_length)
        grad = torch.zeros_like(theta)
        plus_losses, minus_losses = [], []
        for _ in range(n_directions):
            # Unit-norm Rademacher direction.  This avoids update magnitude
            # exploding with soft_len * hidden_dim.
            direction = torch.empty_like(theta).bernoulli_(0.5).mul_(2.0).sub_(1.0).div_(dim_sqrt)
            theta.add_(sigma * direction)
            lp = batch_loss_no_grad(model, tokenizer, theta, batch, device, max_length)
            theta.add_(-2.0 * sigma * direction)
            lm = batch_loss_no_grad(model, tokenizer, theta, batch, device, max_length)
            theta.add_(sigma * direction)
            grad.add_(((lp - lm) / (2.0 * sigma)) * direction)
            plus_losses.append(lp)
            minus_losses.append(lm)
        grad.div_(float(n_directions))
        # Conservative clipping because SPSA estimates can be noisy.
        gnorm = float(torch.linalg.vector_norm(grad).detach().cpu())
        if math.isfinite(gnorm) and gnorm > 5.0:
            grad.mul_(5.0 / (gnorm + 1e-12))
            gnorm = 5.0
        t = step + 1
        m.mul_(beta1).add_(grad, alpha=1 - beta1)
        v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        mhat = m / (1 - beta1 ** t)
        vhat = v / (1 - beta2 ** t)
        theta.addcdiv_(mhat, vhat.sqrt().add_(eps), value=-lr)
        loss_history.append(base_loss)
        if step == 0 or (step + 1) % max(1, train_steps // 5) == 0:
            print(json.dumps({
                'event': 'softprompt_train_zo',
                'step': step + 1,
                'train_steps': train_steps,
                'base_loss': base_loss,
                'plus_loss_mean': float(np.mean(plus_losses)) if plus_losses else float('nan'),
                'minus_loss_mean': float(np.mean(minus_losses)) if minus_losses else float('nan'),
                'grad_norm_est': gnorm,
                'lr': lr,
                'sigma': sigma,
                'n_directions': n_directions,
            }, ensure_ascii=False))
    return loss_history


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    ap = argparse.ArgumentParser(description='True model-space soft-prompt post-calibration for MC option scoring.')
    ap.add_argument('--model-id', required=True, help='FP model id or quantized checkpoint path')
    ap.add_argument('--model-tag', required=True)
    ap.add_argument('--load-mode', choices=['fp', 'bnb4', 'gptq', 'awq'], default='gptq')
    ap.add_argument('--base-method', required=True)
    ap.add_argument('--dataset-name', required=True)
    ap.add_argument('--eval-file', required=True)
    ap.add_argument('--out-dir', default='outputs/formal_ext_posthoc/predictions_softprompt')
    ap.add_argument('--calib-frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--soft-len', type=int, default=8)
    ap.add_argument('--train-steps', type=int, default=80)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--optimizer', choices=['zo', 'adam'], default='zo', help='zo is autograd-free and safe for Marlin GPTQ; adam uses backprop when supported')
    ap.add_argument('--zo-sigma', type=float, default=0.05)
    ap.add_argument('--zo-directions', type=int, default=1)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--max-length', type=int, default=1536)
    ap.add_argument('--max-examples', type=int, default=None)
    ap.add_argument('--max-calib-examples', type=int, default=256)
    ap.add_argument('--method-suffix', default='_softprompt')
    ap.add_argument('--skip-existing', action='store_true')
    ap.add_argument('--save-soft-prompt', action='store_true')
    args = ap.parse_args()

    method_name = args.base_method + args.method_suffix
    out_path = Path(args.out_dir) / safe_name(args.model_tag) / safe_name(method_name) / f'{safe_name(args.dataset_name)}.jsonl'
    meta_path = out_path.with_suffix('.meta.json')
    if args.skip_existing and out_path.is_file() and out_path.stat().st_size > 0:
        print(f'[skip_existing_softprompt] {out_path}')
        return

    seed_everything(args.seed)
    rows = read_jsonl(args.eval_file)
    if args.max_examples is not None:
        rows = rows[: args.max_examples]
    calib = [r for r in rows if split_is_calib(str(r.get('id')), args.calib_frac, args.seed)]
    holdout = [r for r in rows if not split_is_calib(str(r.get('id')), args.calib_frac, args.seed)]
    if args.max_calib_examples and len(calib) > args.max_calib_examples:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(calib), size=args.max_calib_examples, replace=False)
        calib = [calib[int(i)] for i in sorted(idx)]
    if not calib or not holdout:
        raise RuntimeError(f'Empty calib/holdout split: calib={len(calib)} holdout={len(holdout)}')

    print(json.dumps({
        'event': 'softprompt_start',
        'model_id': args.model_id,
        'model_tag': args.model_tag,
        'base_method': args.base_method,
        'dataset': args.dataset_name,
        'calib_n': len(calib),
        'holdout_n': len(holdout),
        'soft_len': args.soft_len,
        'train_steps': args.train_steps,
        'lr': args.lr,
        'optimizer': args.optimizer,
        'zo_sigma': args.zo_sigma,
        'zo_directions': args.zo_directions,
        'max_length': args.max_length,
    }, ensure_ascii=False))

    loaded = load_model_and_tokenizer(args.model_id, args.load_mode)
    model, tokenizer = loaded.model, loaded.tokenizer
    if hasattr(model, 'config'):
        model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    if args.load_mode == 'gptq':
        install_marlin_fp16_guard(model)
    emb = model.get_input_embeddings()
    device = next(model.parameters()).device
    with torch.no_grad():
        base_vec = emb.weight.detach().float().mean(dim=0)
        noise = 0.01 * torch.randn(args.soft_len, base_vec.numel(), device=base_vec.device)
        soft_prompt = (base_vec.unsqueeze(0).repeat(args.soft_len, 1) + noise).to(device)
    soft_prompt = torch.nn.Parameter(soft_prompt)

    if args.optimizer == 'zo':
        print(json.dumps({'event': 'softprompt_optimizer', 'name': 'zeroth_order_spsa', 'reason': 'autograd_safe_for_quantized_kernels'}, ensure_ascii=False))
        loss_history = train_softprompt_zeroth_order(
            model=model,
            tokenizer=tokenizer,
            soft_prompt=soft_prompt,
            calib=calib,
            device=device,
            train_steps=args.train_steps,
            lr=args.lr,
            sigma=args.zo_sigma,
            n_directions=args.zo_directions,
            batch_size=args.batch_size,
            max_length=args.max_length,
            seed=args.seed,
        )
    else:
        print(json.dumps({'event': 'softprompt_optimizer', 'name': 'adam_backprop', 'warning': 'requires differentiable quantized backend'}, ensure_ascii=False))
        opt = torch.optim.AdamW([soft_prompt], lr=args.lr, weight_decay=0.0)
        loss_history: list[float] = []
        for step in range(args.train_steps):
            np.random.shuffle(calib)
            losses = []
            for st in range(0, len(calib), args.batch_size):
                batch = calib[st: st + args.batch_size]
                prompts, opts, y = rows_to_batch(batch)
                y = y.to(device)
                opt.zero_grad(set_to_none=True)
                scores = score_options_softprompt(model, tokenizer, soft_prompt, prompts, opts, batch_size=1, max_length=args.max_length)
                loss = torch.nn.functional.cross_entropy(scores, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([soft_prompt], 5.0)
                opt.step()
                losses.append(float(loss.detach().cpu().item()))
            mean_loss = float(np.mean(losses)) if losses else float('nan')
            loss_history.append(mean_loss)
            if step == 0 or (step + 1) % max(1, args.train_steps // 5) == 0:
                print(f'[softprompt_train] step={step+1}/{args.train_steps} loss={mean_loss:.4f}')

    # Evaluation rows such as TruthfulQA can have a variable number of options
    # (e.g., 4 options for one question and 7 for another).  Therefore the
    # per-example score arrays are ragged and must not be concatenated into one
    # rectangular NumPy matrix.  We convert each mini-batch directly into output
    # rows and preserve each example's native score/probability length.
    out_rows = []
    with torch.no_grad():
        for st in tqdm(range(0, len(holdout), args.batch_size), desc=f'softprompt_eval {args.model_tag}/{args.base_method}/{args.dataset_name}'):
            batch = holdout[st: st + args.batch_size]
            prompts, opts, _ = rows_to_batch(batch)
            scores = score_options_softprompt(model, tokenizer, soft_prompt, prompts, opts, batch_size=1, max_length=args.max_length)
            scores_np_batch = scores.detach().cpu().numpy()
            out_rows.extend(apply_output_rows(batch, scores_np_batch, method_name, args.base_method))
    write_jsonl(out_path, out_rows)

    meta = {
        'model_id': args.model_id,
        'model_tag': args.model_tag,
        'base_method': args.base_method,
        'method_name': method_name,
        'dataset': args.dataset_name,
        'eval_file': args.eval_file,
        'calib_frac': args.calib_frac,
        'seed': args.seed,
        'calib_n': len(calib),
        'holdout_n': len(holdout),
        'soft_len': args.soft_len,
        'train_steps': args.train_steps,
        'lr': args.lr,
        'optimizer': args.optimizer,
        'zo_sigma': args.zo_sigma,
        'zo_directions': args.zo_directions,
        'batch_size': args.batch_size,
        'max_length': args.max_length,
        'max_calib_examples': args.max_calib_examples,
        'loss_history': loss_history,
        'final_loss': loss_history[-1] if loss_history else None,
        'pid': os.getpid(),
    }
    ensure_dir(meta_path.parent)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    if args.save_soft_prompt:
        sp_path = out_path.with_suffix('.softprompt.pt')
        torch.save({'soft_prompt': soft_prompt.detach().cpu(), 'meta': meta}, sp_path)
        print(f'[saved_soft_prompt] {sp_path}')
    print(f'[saved] {out_path} ({len(out_rows)} rows)')
    print(f'[saved] {meta_path}')


if __name__ == '__main__':
    main()
