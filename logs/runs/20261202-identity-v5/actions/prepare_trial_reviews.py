from pathlib import Path
import json,sys
sys.path.insert(0,'evaluation/persistence')
from semantic_review import packet

p=Path('build/identity-v5')
t=p/'name-trial'
read=lambda path:json.loads(path.read_text())
old={**read(p/'final-review/items.json'),**read(p/'shared/review/items.json')}
items=read(t/'stream-review/items.json')
index={'shared':read(t/'stream-review/index.json')['trial']}
for s in ('dev','locked','fresh'):
    f=t/(s+'.json')
    if not f.exists():continue
    mani=read(p/'fresh-manifest.json' if s=='fresh' else Path('build/grounding-v4/manifest.json'))['splits'][s]
    raw=read(f)
    if len(raw['streams'])!=len(mani):continue
    batch, rows=packet(mani,raw,'5')
    items.update(batch);index[s]=rows
(t/'review').mkdir(exist_ok=True)
for name,v in [('all',items),('new-items',{k:v for k,v in items.items() if k not in old}),('index',index)]:
 (t/'review'/(name+'.json')).write_text(json.dumps(v,ensure_ascii=False))
print('arms', {k:len(v) for k,v in index.items()}, 'additional distinct judgments', len(items.keys()-old.keys()))
