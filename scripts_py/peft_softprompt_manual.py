from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from dpq.io import read_jsonl, write_jsonl, safe_name
from dpq.metrics import entropy
from dpq.modeling import scores_to_probs


DEFAULT_INIT_TEXT = (
    "This task asks the language model to produce calibrated, reliable answers. "
    "When the evidence is uncertain, preserve uncertainty; when an answer is supported, choose carefully. "
    "Calibrate confidence, avoid overconfidence, and answer the multiple-choice question."
)


def get_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def load_quantized_model(model_id: str, load_mode: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dtype = get_dtype()
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto",
    }
    if load_mode == "bnb4":
        from transformers import BitsAndBytesConfig
        qconfig = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["quantization_config"] = qconfig
        # transformers 5.x prefers dtype; older versions accept torch_dtype.
        kwargs["dtype"] = dtype
    elif load_mode == "fp":
        kwargs["dtype"] = dtype
    elif load_mode == "gptq":
        # This path is provided for diagnostics. For faithful training we recommend bnb4,
        # because GPTQ/Marlin may not expose an autograd path to input embeddings.
        pass
    else:
        raise ValueError(f"Unsupported load_mode={load_mode}; use bnb4/fp/gptq")
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


def model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_input_embedding(model):
    emb = model.get_input_embeddings()
    if emb is None:
        raise RuntimeError("model.get_input_embeddings() returned None")
    return emb


def init_soft_prompt(model, tokenizer, soft_len: int, init_text: str, seed: int) -> nn.Parameter:
    device = model_device(model)
    emb = get_input_embedding(model)
    weight = emb.weight.detach()
    embed_dim = int(weight.shape[-1])
    torch.manual_seed(seed)
    ids = tokenizer(init_text, add_special_tokens=False).input_ids if init_text else []
    if len(ids) >= soft_len:
        ids = ids[:soft_len]
        init = emb(torch.tensor(ids, device=device)).detach().float()
    elif len(ids) > 0:
        init = emb(torch.tensor(ids, device=device)).detach().float()
        pad_n = soft_len - init.shape[0]
        std = float(weight.float().std().item()) if weight.numel() else 0.02
        pad = torch.randn(pad_n, embed_dim, device=device, dtype=torch.float32) * max(std, 1e-3)
        init = torch.cat([init, pad], dim=0)
    else:
        std = float(weight.float().std().item()) if weight.numel() else 0.02
        init = torch.randn(soft_len, embed_dim, device=device, dtype=torch.float32) * max(std, 1e-3)
    return nn.Parameter(init)


def encode_gold_example(tokenizer, row: dict[str, Any], max_length: int):
    prompt = row["prompt"]
    opts = row["options"]
    gold_idx = int(row["gold_idx"])
    gold = opts[gold_idx]
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    opt_ids = tokenizer(gold, add_special_tokens=False).input_ids
    if len(opt_ids) == 0:
        opt_ids = [tokenizer.eos_token_id]
    max_prompt_len = max(1, max_length - len(opt_ids))
    prompt_ids = prompt_ids[-max_prompt_len:]
    ids = prompt_ids + opt_ids
    labels = [-100] * len(prompt_ids) + opt_ids
    return ids, labels


def build_inputs_from_ids(model, soft_prompt: nn.Parameter, input_ids: list[int], labels: list[int]):
    device = model_device(model)
    emb = get_input_embedding(model)
    ids = torch.tensor([input_ids], device=device, dtype=torch.long)
    token_embeds = emb(ids)
    target_dtype = token_embeds.dtype
    soft = soft_prompt.to(device=device, dtype=target_dtype).unsqueeze(0)
    inputs_embeds = torch.cat([soft, token_embeds], dim=1)
    attn = torch.ones(inputs_embeds.shape[:2], device=device, dtype=torch.long)
    prefix_labels = torch.full((1, soft.shape[1]), -100, device=device, dtype=torch.long)
    label_tensor = torch.tensor([labels], device=device, dtype=torch.long)
    full_labels = torch.cat([prefix_labels, label_tensor], dim=1)
    return inputs_embeds, attn, full_labels


def train_soft_prompt(
    model,
    tokenizer,
    rows: list[dict[str, Any]],
    soft_prompt: nn.Parameter,
    *,
    train_epochs: int,
    train_steps: int | None,
    lr: float,
    weight_decay: float,
    max_length: int,
    seed: int,
    log_every: int,
):
    rng = random.Random(seed)
    opt = torch.optim.AdamW([soft_prompt], lr=lr, weight_decay=weight_decay)
    encoded = [encode_gold_example(tokenizer, r, max_length) for r in rows]
    if not encoded:
        raise RuntimeError("No calibration examples for soft-prompt training")
    total_updates = train_steps if train_steps and train_steps > 0 else train_epochs * len(encoded)
    initial = soft_prompt.detach().clone()
    print(json.dumps({
        "event": "peft_softprompt_train_start",
        "n_calib": len(encoded),
        "train_epochs": train_epochs,
        "train_steps": train_steps,
        "total_updates": total_updates,
        "lr": lr,
        "weight_decay": weight_decay,
    }))
    model.eval()
    for step in range(1, total_updates + 1):
        ids, labels = encoded[(step - 1) % len(encoded)] if train_steps is None else encoded[rng.randrange(len(encoded))]
        opt.zero_grad(set_to_none=True)
        inputs_embeds, attn, full_labels = build_inputs_from_ids(model, soft_prompt, ids, labels)
        out = model(inputs_embeds=inputs_embeds, attention_mask=attn, labels=full_labels, use_cache=False)
        loss = out.loss
        loss.backward()
        grad_norm = float(soft_prompt.grad.detach().float().norm().item()) if soft_prompt.grad is not None else 0.0
        opt.step()
        delta = float((soft_prompt.detach().float() - initial.float()).norm().item())
        if step == 1 or step == total_updates or step % max(1, log_every) == 0:
            print(json.dumps({
                "event": "peft_softprompt_train_step",
                "step": step,
                "total_updates": total_updates,
                "loss": float(loss.detach().float().item()),
                "grad_norm": grad_norm,
                "delta_norm": delta,
            }))
    final_delta = float((soft_prompt.detach().float() - initial.float()).norm().item())
    print(json.dumps({"event": "peft_softprompt_train_done", "final_delta_norm": final_delta}))


@torch.no_grad()
def score_one_option(model, tokenizer, soft_prompt: nn.Parameter, prompt: str, option: str, max_length: int, length_normalize: bool = True) -> float:
    row = {"prompt": prompt, "options": [option], "gold_idx": 0}
    ids, labels = encode_gold_example(tokenizer, row, max_length)
    inputs_embeds, attn, full_labels = build_inputs_from_ids(model, soft_prompt, ids, labels)
    out = model(inputs_embeds=inputs_embeds, attention_mask=attn, labels=full_labels, use_cache=False)
    n = sum(1 for x in labels if x != -100)
    loss = float(out.loss.detach().float().item())
    if length_normalize:
        return -loss
    return -loss * max(1, n)


@torch.no_grad()
def score_options_peft_softprompt(model, tokenizer, soft_prompt, prompts, options, max_length: int, length_normalize: bool = True):
    grouped = []
    for prompt, opts in zip(prompts, options):
        scores = [score_one_option(model, tokenizer, soft_prompt, prompt, opt, max_length, length_normalize) for opt in opts]
        grouped.append(scores)
    return grouped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--load-mode", choices=["bnb4", "fp", "gptq"], default="bnb4")
    ap.add_argument("--base-method", default="bnb_nf4")
    ap.add_argument("--dataset-name", required=True)
    ap.add_argument("--eval-file", required=True)
    ap.add_argument("--out-dir", default="outputs/formal_ext_peft_softprompt/predictions")
    ap.add_argument("--calib-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--soft-len", type=int, default=256)
    ap.add_argument("--train-epochs", type=int, default=3)
    ap.add_argument("--train-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=1)  # reserved, batch size 1 follows the reference setting
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--max-calib-examples", type=int, default=128)
    ap.add_argument("--init-text", default=DEFAULT_INIT_TEXT)
    ap.add_argument("--method-suffix", default="_peft_softprompt")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-length-normalize", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out_dir) / safe_name(args.model_tag) / safe_name(args.base_method + args.method_suffix) / f"{safe_name(args.dataset_name)}.jsonl"
    if args.skip_existing and out_path.exists() and out_path.stat().st_size > 0:
        print(f"[skip_existing_peft_softprompt] {out_path}")
        return

    rows = read_jsonl(args.eval_file)
    if args.max_examples is not None:
        rows = rows[: args.max_examples]
    rng = random.Random(args.seed)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    n_calib = min(args.max_calib_examples, max(1, int(round(len(rows) * args.calib_frac))))
    calib_ids = set(idxs[:n_calib])
    calib_rows = [rows[i] for i in idxs[:n_calib]]
    holdout_rows = [r for i, r in enumerate(rows) if i not in calib_ids]
    print(json.dumps({
        "event": "peft_softprompt_start",
        "model_id": args.model_id,
        "model_tag": args.model_tag,
        "load_mode": args.load_mode,
        "base_method": args.base_method,
        "dataset": args.dataset_name,
        "calib_n": len(calib_rows),
        "holdout_n": len(holdout_rows),
        "soft_len": args.soft_len,
        "train_epochs": args.train_epochs,
        "train_steps": args.train_steps,
        "lr": args.lr,
    }, ensure_ascii=False))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model, tokenizer = load_quantized_model(args.model_id, args.load_mode)
    soft_prompt = init_soft_prompt(model, tokenizer, args.soft_len, args.init_text, args.seed)
    train_soft_prompt(
        model,
        tokenizer,
        calib_rows,
        soft_prompt,
        train_epochs=args.train_epochs,
        train_steps=args.train_steps if args.train_steps > 0 else None,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_length=args.max_length,
        seed=args.seed,
        log_every=max(1, (args.train_steps if args.train_steps > 0 else args.train_epochs * max(1, len(calib_rows))) // 5),
    )

    out_rows = []
    chunk_size = max(1, args.batch_size)
    for start in tqdm(range(0, len(holdout_rows), chunk_size), desc=f"peft_softprompt_eval {args.model_tag}/{args.dataset_name}"):
        chunk = holdout_rows[start:start + chunk_size]
        prompts = [r["prompt"] for r in chunk]
        opts = [r["options"] for r in chunk]
        grouped = score_options_peft_softprompt(
            model, tokenizer, soft_prompt, prompts, opts, max_length=args.max_length,
            length_normalize=not args.no_length_normalize,
        )
        for r, scores in zip(chunk, grouped):
            probs = scores_to_probs(scores)
            pred_idx = int(np.argmax(probs))
            gold_idx = int(r["gold_idx"])
            conf = float(probs[pred_idx])
            out_rows.append({
                "id": r["id"],
                "dataset": args.dataset_name,
                "model_tag": args.model_tag,
                "method": args.base_method + args.method_suffix,
                "load_mode": args.load_mode,
                "model_id": args.model_id,
                "scores": [float(x) for x in scores],
                "probs": [float(x) for x in probs],
                "pred_idx": pred_idx,
                "gold_idx": gold_idx,
                "correct": pred_idx == gold_idx,
                "confidence": conf,
                "entropy": entropy(probs),
                "is_unknown": bool(r.get("is_unknown", False)),
                "option_texts": r.get("option_texts", []),
            })

    write_jsonl(out_path, out_rows)
    meta = {
        "model_id": args.model_id,
        "model_tag": args.model_tag,
        "load_mode": args.load_mode,
        "base_method": args.base_method,
        "method": args.base_method + args.method_suffix,
        "dataset": args.dataset_name,
        "eval_file": args.eval_file,
        "n_calib": len(calib_rows),
        "n_holdout": len(holdout_rows),
        "soft_len": args.soft_len,
        "train_epochs": args.train_epochs,
        "train_steps": args.train_steps,
        "lr": args.lr,
        "seed": args.seed,
        "init_text_prefix": args.init_text[:200],
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out_path} ({len(out_rows)} rows)")
    print(f"[saved] {out_path.with_suffix('.meta.json')}")


if __name__ == "__main__":
    main()
