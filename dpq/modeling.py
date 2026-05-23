from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import numpy as np
import torch

@dataclass
class LoadedModel:
    model: object
    tokenizer: object

    def __iter__(self):
        # Backward-compatible unpacking: model, tok = load_model_and_tokenizer(...)
        yield self.model
        yield self.tokenizer

def scores_to_probs(scores):
    arr=np.asarray(scores,dtype=np.float64)
    m=np.max(arr) if arr.size else 0.0
    e=np.exp(arr-m)
    return (e/max(e.sum(),1e-12)).astype(float).tolist()

def load_model_and_tokenizer(model_id: str, load_mode: str='fp', dtype=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    load_mode=(load_mode or 'fp').lower()
    kwargs={'device_map':'auto', 'trust_remote_code':True}
    if dtype is None:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported(): dtype=torch.bfloat16
        else: dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    if load_mode in {'fp','full','float'}:
        kwargs['torch_dtype']=dtype
    elif load_mode in {'bnb4','bnb_nf4','nf4'}:
        kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    elif load_mode in {'gptq','awq','quantized'}:
        kwargs['torch_dtype']=dtype
    else:
        kwargs['torch_dtype']=dtype
    tok=AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side='left'
    model=AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return LoadedModel(model=model, tokenizer=tok)

@torch.no_grad()
def _score_one(model, tokenizer, prompt: str, option: str, max_length: int=2048, length_normalize: bool=True) -> float:
    text=prompt + option
    enc=tokenizer(text, return_tensors='pt', truncation=True, max_length=max_length)
    prompt_enc=tokenizer(prompt, return_tensors='pt', truncation=True, max_length=max_length)
    device=next(model.parameters()).device
    input_ids=enc['input_ids'].to(device)
    attn=enc.get('attention_mask', None)
    if attn is not None: attn=attn.to(device)
    out=model(input_ids=input_ids, attention_mask=attn)
    logp=torch.log_softmax(out.logits[:, :-1, :], dim=-1)
    labels=input_ids[:, 1:]
    tok_logp=logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)[0]
    # token positions corresponding to option tokens after prompt.
    start=max(0, prompt_enc['input_ids'].shape[1]-1)
    opt_vals=tok_logp[start:]
    if opt_vals.numel()==0:
        return float('-inf')
    val=opt_vals.mean() if length_normalize else opt_vals.sum()
    return float(val.detach().cpu())

def score_options(model, tokenizer, prompts: list[str], options: list[list[str]], batch_size: int=1, max_length: int=2048, length_normalize: bool=True):
    # Simple robust implementation; batch_size is accepted for API compatibility.
    all_scores=[]
    for prompt, opts in zip(prompts, options):
        all_scores.append([_score_one(model, tokenizer, prompt, str(opt), max_length=max_length, length_normalize=length_normalize) for opt in opts])
    return all_scores
