#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_IDS = {
    'qwen25_05b': 'Qwen/Qwen2.5-0.5B-Instruct',
    'qwen25_1p5b': 'Qwen/Qwen2.5-1.5B-Instruct',
    'qwen25_3b': 'Qwen/Qwen2.5-3B-Instruct',
    'qwen25_7b': 'Qwen/Qwen2.5-7B-Instruct',
    'mistral7b_v03': 'mistralai/Mistral-7B-Instruct-v0.3',
    'llama32_1b_instruct': 'meta-llama/Llama-3.2-1B-Instruct',
    'llama32_3b_instruct': 'meta-llama/Llama-3.2-3B-Instruct',
    'llama31_8b_instruct': 'meta-llama/Llama-3.1-8B-Instruct',
}

# Conservative lower bounds for total safetensors size. We deliberately keep
# these loose because repos sometimes include different shard layouts.
MIN_SAFETENSORS_GB = {
    'qwen25_7b': 12.0,
    'mistral7b_v03': 13.0,
    'llama31_8b_instruct': 13.0,
}


def repo_from_arg(x: str) -> str:
    return MODEL_IDS.get(x, x)


def verify_snapshot(path: Path, min_gb: float | None = None) -> dict:
    if not path.exists():
        raise RuntimeError(f'snapshot path does not exist: {path}')
    config_ok = (path / 'config.json').exists()
    tok_ok = any((path / name).exists() for name in ['tokenizer.json', 'tokenizer.model', 'tokenizer_config.json'])
    shards = sorted(path.glob('*.safetensors'))
    total = sum(p.stat().st_size for p in shards if p.is_file())
    out = {
        'snapshot_path': str(path),
        'config_ok': config_ok,
        'tokenizer_file_seen': tok_ok,
        'num_safetensors': len(shards),
        'total_safetensors_gb': round(total / (1024 ** 3), 3),
        'safetensors': [p.name for p in shards[:20]],
    }
    if not config_ok:
        raise RuntimeError('missing config.json')
    if not tok_ok:
        print('[warn] tokenizer file not detected in snapshot; continuing because some repos use auxiliary files')
    if min_gb is not None and total < min_gb * (1024 ** 3):
        raise RuntimeError(f'safetensors total too small: {out["total_safetensors_gb"]}GB < {min_gb}GB')
    if not shards:
        print('[warn] no safetensors found; repository may use bin files or lazy refs')
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description='Robust HuggingFace snapshot download with retries and size verification.')
    ap.add_argument('--repo-id', required=True, help='HF repo id or project model tag')
    ap.add_argument('--cache-dir', default='.hf_cache/hub')
    ap.add_argument('--retries', type=int, default=20)
    ap.add_argument('--sleep', type=float, default=30.0)
    ap.add_argument('--max-workers', type=int, default=1)
    ap.add_argument('--min-safetensors-gb', type=float, default=None)
    ap.add_argument('--local-files-only', action='store_true')
    ap.add_argument('--allow-patterns', default=None, help='Comma-separated allow patterns, e.g. *.json,*.safetensors')
    args = ap.parse_args()

    repo = repo_from_arg(args.repo_id)
    model_tag = args.repo_id if args.repo_id in MODEL_IDS else None
    min_gb = args.min_safetensors_gb
    if min_gb is None and model_tag in MIN_SAFETENSORS_GB:
        min_gb = MIN_SAFETENSORS_GB[model_tag]
    allow_patterns = None
    if args.allow_patterns:
        allow_patterns = [x.strip() for x in args.allow_patterns.split(',') if x.strip()]

    os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '1800')
    os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '120')
    print(json.dumps({
        'event': 'hf_snapshot_retry_start',
        'repo': repo,
        'cache_dir': args.cache_dir,
        'HF_ENDPOINT': os.environ.get('HF_ENDPOINT'),
        'HF_HOME': os.environ.get('HF_HOME'),
        'retries': args.retries,
        'max_workers': args.max_workers,
        'min_safetensors_gb': min_gb,
        'local_files_only': args.local_files_only,
    }, ensure_ascii=False))

    last_exc: Exception | None = None
    for i in range(1, args.retries + 1):
        print(f'===== snapshot_download attempt {i}/{args.retries}: {repo} =====')
        try:
            path = snapshot_download(
                repo_id=repo,
                cache_dir=args.cache_dir,
                max_workers=args.max_workers,
                local_files_only=args.local_files_only,
                allow_patterns=allow_patterns,
            )
            info = verify_snapshot(Path(path), min_gb=min_gb)
            print(json.dumps({'event': 'hf_snapshot_verified', **info}, ensure_ascii=False, indent=2))
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            print(f'[snapshot_attempt_failed] attempt={i}/{args.retries} error={type(exc).__name__}: {exc}')
            if i < args.retries:
                time.sleep(args.sleep)
    raise RuntimeError(f'All snapshot attempts failed for {repo}: {last_exc}')


if __name__ == '__main__':
    main()
