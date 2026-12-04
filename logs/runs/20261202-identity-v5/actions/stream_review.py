"""Blind every initial proposed identity on the authentic mixed-source stream."""
import json
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
from itertools import zip_longest

import argparse
p = argparse.ArgumentParser()
p.add_argument("--trial", action="store_true")
trial = p.parse_args().trial
root=Path("build/identity-v5/shared")
docs=json.loads((root/"cohort.json").read_text())
timeline=[(doc["doc"],i,s["text"]) for i,t in enumerate(zip_longest(*(d["sentences"] for d in docs))) for doc,s in zip(docs,t) if s]
positions={(d,i):n for n,(d,i,t) in enumerate(timeline)}
items={};indexes={}
for arm in (("trial",) if trial else ("4","profile","5")):
    path = root.parent/"name-trial/stream.json" if trial else root/f"v{arm}.json"
    rows=json.loads(path.read_text())["observations"]
    earlier=[]
    indexes[arm]=[]
    for row in rows:
        if row["primary"]:continue
        order=positions[row["doc"],row["sentence"]]
        a,b=row["span"]
        d=row["decisions"][0]
        loc=[order,a,b]
        if d["action"]=="link":
            witness=[];alternatives=[]
            for l, decisions in earlier:
                if l[0]==order and l[2]>a:continue
                asof=[x for x in decisions if x["commit_order"]<=d["commit_order"]]
                if not asof:continue
                ent=asof[-1].get("entity")
                if ent==d["entity"]:witness.append(l)
                elif ent in d["candidates"] or order-l[0] <= 2:alternatives.append(l)
            if not witness: raise ValueError((arm,loc))
            item=dict(text=[{"source":n,"text":t} for n,_,t in timeline[:order+1]],target=loc,prior_mentions_of_proposed_entity=witness,other_earlier_mentions=alternatives)
            k=sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()[:20]
            items[k]=item
            indexes[arm].append(dict(item=k,doc=row["doc"],sentence=row["sentence"],span=[a,b]))
        earlier.append((loc,row["decisions"]))
folder=(root.parent/"name-trial/stream-review") if trial else (root/"review");folder.mkdir(exist_ok=True)
(folder/"items.json").write_text(json.dumps(dict(sorted(items.items(), key=lambda pair:(pair[1]["target"],pair[0]))),ensure_ascii=False))
(folder/"index.json").write_text(json.dumps(indexes,indent=2))
print(len(items),{k:len(v) for k,v in indexes.items()})
