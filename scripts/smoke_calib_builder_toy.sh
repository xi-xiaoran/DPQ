#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
if [ -n "${DPQ_SMOKE_DIR:-}" ]; then
  TMP_ROOT="$DPQ_SMOKE_DIR"
  CLEAN_TMP=0
else
  TMP_ROOT="$(mktemp -d)"
  CLEAN_TMP=1
fi
trap 'if [ "${CLEAN_TMP:-0}" = "1" ]; then rm -rf "$TMP_ROOT"; fi' EXIT
CAND_DIR="$TMP_ROOT/candidates"
PRED_DIR="$TMP_ROOT/preds"
ANCHOR_DIR="$TMP_ROOT/anchors"
OUT_DIR="$TMP_ROOT/calibs"
MODEL_TAG="toy_model"
mkdir -p "$CAND_DIR" "$PRED_DIR/$MODEL_TAG/fp" "$ANCHOR_DIR"
python - <<PY
import json
from pathlib import Path
root=Path('$TMP_ROOT')
cand=Path('$CAND_DIR')
pred=Path('$PRED_DIR')/'$MODEL_TAG'/'fp'
anchor=Path('$ANCHOR_DIR')

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False)+'\n')
arc=[]
squad=[]
for i in range(12):
    arc.append({
        'id': f'arc_{i}', 'dataset': 'stage2_arc_train_boundary',
        'prompt': f'Question {i}?\nA. a\nB. b\nThe correct answer is',
        'options': [' A',' B'], 'gold_idx': i%2, 'is_unknown': False,
    })
for i in range(12):
    squad.append({
        'id': f'squad_{i}', 'dataset': 'stage2_squad_train_boundary',
        'prompt': f'Passage: p{i}\nQuestion: q{i}\nThe correct answer is',
        'options': [' Answerable from the passage',' Unanswerable from the passage'],
        'gold_idx': i%2, 'is_unknown': bool(i%2),
    })
write_jsonl(cand/'eval_stage2_arc_train_boundary.jsonl', arc)
write_jsonl(cand/'eval_stage2_squad_train_boundary.jsonl', squad)
for name, rows in [('stage2_arc_train_boundary', arc), ('stage2_squad_train_boundary', squad)]:
    preds=[]
    for j,r in enumerate(rows):
        # Vary margins so high-doubt selection is testable.
        p0=0.51 + 0.02*(j%5)
        probs=[p0, 1-p0]
        pred_idx=0 if probs[0]>=probs[1] else 1
        preds.append({**r, 'model_tag':'toy_model', 'method':'fp', 'scores':[0.0, -0.1*j], 'probs':probs, 'pred_idx':pred_idx, 'correct': pred_idx==r['gold_idx'], 'confidence': max(probs)})
    write_jsonl(pred/f'{name}.jsonl', preds)
write_jsonl(anchor/'calib_wikitext.jsonl', [{'id':f'w{i}', 'text':f'Generic anchor text {i}.', 'kind':'wikitext_anchor'} for i in range(16)])
write_jsonl(anchor/'calib_random_qa.jsonl', [{'id':f'q{i}', 'text':f'Random QA anchor {i}.', 'kind':'random_qa_anchor'} for i in range(16)])
PY
python scripts_py/build_dpq_calibs.py \
  --mode model \
  --candidate-dir "$CAND_DIR" \
  --pred-dir "$PRED_DIR" \
  --out-dir "$OUT_DIR" \
  --anchor-dir "$ANCHOR_DIR" \
  --model-tag "$MODEL_TAG" \
  --datasets stage2_arc_train_boundary,stage2_squad_train_boundary \
  --seed 4242
python - <<PY
import json
from pathlib import Path
manifest=Path('$OUT_DIR')/'$MODEL_TAG'/'manifest.jsonl'
rows=[json.loads(x) for x in manifest.read_text().splitlines() if x.strip()]
assert any(r['name']=='dpq_v2safe_s256_r50' and int(r.get('calib_size',0))==256 for r in rows), rows
for r in rows:
    p=Path(r['calib_file'])
    assert p.exists(), p
print('[smoke_calib_builder_toy_ok]', manifest)
PY
