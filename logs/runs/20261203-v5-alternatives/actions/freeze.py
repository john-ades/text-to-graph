"""Freeze three pairs using metadata before exposing any predictions."""
import itertools
import json
import re
import sys
from hashlib import sha256
from pathlib import Path

sys.path.insert(0,'evaluation/persistence')
from semantic_stream import corpus

root=Path('build/identity-v5')
out=Path('build/v5-alternatives')
eligible=json.loads((root/'validation-stream/eligible.json').read_text())
used={d['source'] for f in ('build/grounding-v4/manifest.json','build/identity-v5/fresh-manifest.json') for split in json.loads(Path(f).read_text())['splits'].values() for d in split}
used.update(d['source'] for group in ('shared','validation-stream') for d in json.loads((root/group/'cohort.json').read_text()))
origins={d['source']:d['doc'] for d in eligible['splits']['locked'] if d['source'] not in used}
for f,digest in eligible['inputs'].items():
    data=Path(f).read_bytes()
    assert sha256(data).hexdigest()==digest
    for doc in re.split(r'(?=^# newdoc id = )',data.decode(),flags=re.M):
        name=re.match(r'# newdoc id = (GUM_fiction_\w+)',doc)
        if name:
            src=re.search(r'^# meta::sourceURL = (.+)$',doc,re.M)
            url=src[1] if src else name[1]
            if url not in used:origins.setdefault(url,name[1])
manifest=out/'eligible.json'
manifest.write_text(json.dumps(dict(inputs=eligible['inputs'],splits={'locked':[{'source':k,'doc':v} for k,v in origins.items()]})))
docs=corpus(manifest)
ids={n:{a['identity'] for s in d['sentences'] for a in s['annotations'] if a.get('identity') and a['type'] in {'place','person','organization','object'}} for n,d in docs.items()}
pairs=sorted((len(docs[a]['sentences'])+len(docs[b]['sentences']),a,b) for a,b in itertools.combinations(sorted(docs),2) if ids[a]&ids[b])
taken=set();seen=set()
for i,types in enumerate(({'textbook','academic','whow'},{'fiction'},set()),1):
    for length,a,b in pairs:
        if taken & {a,b} or not ((ids[a]&ids[b])-seen) or types and not types.intersection({a.split('_')[1],b.split('_')[1]}): continue
        folder=out/f'pair-{i}';folder.mkdir(exist_ok=True)
        with (folder/'cohort.json').open('x') as f:json.dump([docs[a],docs[b]],f,ensure_ascii=False)
        taken.update([a,b]);seen.update(ids[a]&ids[b]);print(i,length)
        break
assert len(taken)==6 and sum(len(docs[x]['sentences']) for x in taken)==204
