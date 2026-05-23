#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE_METHODS = [
    ('fp', 'fp', '', '', 'base', ''),
    ('bnb_nf4', 'bnb4', '', '', 'base', ''),
]

GPTQ_BASE = [
    ('gptq4_wikitext', 'gptq', 'wikitext', 'data/formal/calib_wikitext.jsonl', 'formal_base', '128'),
    ('gptq4_random_qa', 'gptq', 'random_qa', 'data/formal/calib_random_qa.jsonl', 'formal_base', '128'),
]


def add_manifest(rows: list[tuple[str, str, str, str, str, str]], manifest: Path, family: str) -> None:
    if not manifest.exists():
        return
    for line in manifest.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        name = str(r.get('name', '')).strip()
        calib_file = str(r.get('calib_file', '')).strip()
        if not name or not calib_file:
            continue
        method = name if name.startswith('gptq4_') else f'gptq4_{name}'
        calib_name = name[len('gptq4_'):] if name.startswith('gptq4_') else name
        calib_size = str(int(r.get('calib_size', 128)))
        rows.append((method, 'gptq', calib_name, calib_file, family, calib_size))


def main() -> None:
    ap = argparse.ArgumentParser(description='Emit method plan TSV for extra-dataset streaming runs.')
    ap.add_argument('--model-tag', required=True)
    ap.add_argument('--formal-calib-dir', default='data/formal_ablation_calibs')
    ap.add_argument('--dataselect-calib-dir', default='data/formal_dataselect_calibs')
    ap.add_argument('--component-calib-dir', default='data/formal_component_calibs')
    ap.add_argument('--include-families', default='all', help='all or comma-separated: base,formal,dataselect,component')
    args = ap.parse_args()

    inc = {x.strip() for x in args.include_families.replace(',', ' ').split() if x.strip()}
    if not inc or 'all' in inc:
        inc = {'base', 'formal', 'dataselect', 'component'}

    rows: list[tuple[str, str, str, str, str, str]] = []
    if 'base' in inc:
        rows.extend(BASE_METHODS)
        rows.extend(GPTQ_BASE)
    if 'formal' in inc:
        add_manifest(rows, Path(args.formal_calib_dir) / args.model_tag / 'manifest.jsonl', 'formal_ablation')
    if 'dataselect' in inc:
        add_manifest(rows, Path(args.dataselect_calib_dir) / args.model_tag / 'manifest.jsonl', 'dataselect')
    if 'component' in inc:
        add_manifest(rows, Path(args.component_calib_dir) / args.model_tag / 'manifest.jsonl', 'component')

    seen: set[str] = set()
    for method, load_mode, calib_name, calib_file, family, calib_size in rows:
        if method in seen:
            continue
        seen.add(method)
        print('\t'.join([method, load_mode, calib_name, calib_file, family, calib_size]))


if __name__ == '__main__':
    main()
