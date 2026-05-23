from __future__ import annotations
import json, re
from pathlib import Path
from typing import Any, Iterable

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows=[]
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    p=Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False)+'\n')
    tmp.replace(p)

def safe_name(x: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(x)).strip('_')
