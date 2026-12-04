"""Assemble all arms into one blind, deduplicated review, with a private reverse index."""
import json
from pathlib import Path
import sys
sys.path.insert(0,"evaluation/persistence")
from semantic_review import packet

out=Path('build/identity-v5')
read=lambda p:json.loads(p.read_text())
base=Path('build/grounding-v4')
legacy=read(base/'manifest.json')['splits']
items=read(out/'review/items.json')
index={}
for split,file in [('dev','dev-frozen'),('locked','locked'),('fresh','')]:
    docs=legacy[split] if split in legacy else read(out/'fresh-manifest.json')['splits'][split]
    path=out/'frozen'/f'{split}.json'
    if not path.exists():continue
    frozen=read(path)
    if len(frozen['streams'])!=len(docs):continue
    for arm in (['4','phrase','verifier','5'] if split!='fresh' else ['4','5']):
        predictions=read(base/f'{file}.json') if arm=='4' and file else frozen
        subset,rows=packet(docs,predictions,arm)
        items.update(subset)
        index[f'{split}/{arm}']=rows
folder=out/'final-review'
folder.mkdir(exist_ok=True)
known=set(read(out/'review/items.json'))
for f,v in [('new-items',{k:items[k] for k in sorted(items.keys()-known)}),('items',dict(sorted(items.items()))),('index',index)]:
    (folder/f'{f}.json').write_text(json.dumps(v,ensure_ascii=False,indent=2))
print('available arms',list(index),'additional blind items',len(items.keys()-known))
