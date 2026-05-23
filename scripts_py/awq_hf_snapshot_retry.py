#!/usr/bin/env python3
import argparse, json, os, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo-id', '--repo', dest='repo_id', required=True)
    ap.add_argument('--cache-dir', default='.hf_cache/hub')
    ap.add_argument('--retries', type=int, default=20)
    ap.add_argument('--max-workers', type=int, default=1)
    ap.add_argument('--min-safetensors-gb', type=float, default=0.0)
    ap.add_argument('--local-files-only', action='store_true')
    args = ap.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except Exception as e:
        print(json.dumps({'event': 'hf_snapshot_import_error', 'error': repr(e)}), flush=True)
        raise

    print(json.dumps({
        'event': 'hf_snapshot_retry_start',
        'repo': args.repo_id,
        'cache_dir': args.cache_dir,
        'HF_ENDPOINT': os.environ.get('HF_ENDPOINT'),
        'HF_HOME': os.environ.get('HF_HOME'),
        'retries': args.retries,
        'max_workers': args.max_workers,
        'min_safetensors_gb': args.min_safetensors_gb,
        'local_files_only': args.local_files_only,
    }), flush=True)

    last = None
    for attempt in range(1, args.retries + 1):
        print(f'===== snapshot_download attempt {attempt}/{args.retries}: {args.repo_id} =====', flush=True)
        try:
            path = snapshot_download(
                repo_id=args.repo_id,
                cache_dir=args.cache_dir,
                max_workers=args.max_workers,
                local_files_only=args.local_files_only,
                resume_download=True,
            )
            p = Path(path)
            safes = sorted(p.glob('*.safetensors'))
            total = sum(x.stat().st_size for x in safes) / (1024 ** 3)
            ok = (p / 'config.json').exists() and total >= args.min_safetensors_gb
            print(json.dumps({
                'event': 'hf_snapshot_verified' if ok else 'hf_snapshot_suspicious',
                'snapshot_path': str(p),
                'config_ok': (p / 'config.json').exists(),
                'num_safetensors': len(safes),
                'total_safetensors_gb': round(total, 3),
                'safetensors': [x.name for x in safes[:20]],
            }, indent=2), flush=True)
            if ok:
                return
            last = RuntimeError('snapshot did not meet verification threshold')
        except Exception as e:
            last = e
            print(json.dumps({'event': 'hf_snapshot_attempt_failed', 'attempt': attempt, 'error': repr(e)}), flush=True)
        time.sleep(min(60, 5 * attempt))
    raise SystemExit(f'hf snapshot failed after {args.retries} attempts: {last!r}')

if __name__ == '__main__':
    main()
