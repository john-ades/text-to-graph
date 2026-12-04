"""Select the cheapest complete source-disjoint article pair sharing an external identity."""
from hashlib import sha256
import json,sys
from pathlib import Path
sys.path.insert(0,'evaluation/persistence')
from grounding_corpus import gum
from semantic_stream import choose_pair, corpus
root=Path('build/identity-v5')
out=root/'validation-stream'
out.mkdir(exist_ok=True)
a=json.loads(Path('build/grounding-v4/manifest.json').read_text())
b=json.loads((root/'fresh-manifest.json').read_text())
prior={d['source'] for m in (a,b) for split in m['splits'].values() for d in split}
selected={}
for d in gum([Path(k) for k in a['inputs']]):
    if d and d['source'] not in prior:
        selected.setdefault(d['source'],d)
path=out/'eligible.json'
path.write_text(json.dumps(dict(inputs=a['inputs'],splits={'locked':list(selected.values())})))
docs=corpus(path);pair=choose_pair(docs)
with (out/'cohort.json').open('x') as f: json.dump([docs[name] for name in pair],f)
print('eligible works',len(docs),[(d,len(docs[d]['sentences'])) for d in pair])
