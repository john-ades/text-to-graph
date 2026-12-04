"""Tap frozen activations without changing the raw-text model's predictions."""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

out=Path("build/tiny-link-verifier")
prior=Path("build/coref-first")
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                  HF_HUB_CACHE=str(Path(".cache/text-to-graph/identity").resolve()),
                  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",TOKENIZERS_PARALLELISM="false",
                  NLTK_DATA=str((prior/"maverick-env/nltk_data").resolve()))
import numpy as np
import torch
import maverick.models.maverick_model as native
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
native.download_load_spacy=lru_cache(maxsize=1)(native.download_load_spacy)
metadata=json.loads((prior/"model-files.json").read_text())
model=native.Maverick(str(Path(metadata["path"]).parent),device="cpu")
cache={}
profiling="--profile" in sys.argv
tokenize=model.tokenize
def keep_tokenization(*args,**kwargs):
    result=tokenize(*args,**kwargs)
    t=perf_counter()
    cache["map"]=[result["new_token_map"][i] if i is not None else None for i in result["subtoken_map"]]
    if profiling:
        cache["hooks"]+=perf_counter()-t
    return result
model.tokenize=keep_tokenization
def keep_features(_model,_args,result):
    t=perf_counter()
    cache["emb"]=result["last_hidden_state"][0].detach().numpy()
    if profiling:
        cache["hooks"]+=perf_counter()-t
model.model.encoder.register_forward_hook(keep_features)
choose=model.model.create_mention_to_antecedent_singletons
def keep_scores(starts,ends,scores):
    t=perf_counter()
    cache["native"]=(list(zip(starts.tolist(),ends.tolist())),scores[0].detach().numpy())
    if profiling:
        cache["hooks"]+=perf_counter()-t
    return choose(starts,ends,scores)
model.model.create_mention_to_antecedent_singletons=keep_scores

archived={}
for f in [prior/"maverick.jsonl",prior/"pairs/maverick.jsonl"]:
    for line in f.read_text().splitlines():
        v=json.loads(line)
        archived[v["id"]]=v["clusters"]
def canonical(groups):
    return sorted(tuple(sorted(tuple(s) for s in g)) for g in groups)
queries=json.loads((out/"inputs.json").read_text())
if profiling:
    from scipy.special import expit
    saved=np.load(out/"head.npz")
    head_weight,bias=saved["weight"],saved["bias"]
    selected={}
    for r in json.loads((out/"decisions.json").read_text()):
        if r["proposed"] and (r["split"]=="test" or r["id"]=="bio-dvorak"):
            selected.setdefault(r["id"],{})[r["j"]]=r["head_score"]
    queries=[v for v in queries if v["id"] in selected]
    profile=[]
rows,features,matched=[],[],[]
for ix,entry in enumerate(queries):
    text=" ".join(entry["parts"])
    cache.clear()
    cache["hooks"]=0.
    start=perf_counter()
    with torch.inference_mode():
        prediction=model.predict(text)
    times=perf_counter()-start
    t_post=perf_counter()
    tokens=[]
    pos=0
    for token in prediction["tokens"]:
        i=text.index(token,pos)
        assert not text[pos:i].strip()
        tokens.append((i,i+len(token)))
        pos=i+len(token)
    assert not text[pos:].strip()
    clusters=[[(tokens[a][0],tokens[b][1]) for a,b in group] for group in prediction["clusters_token_offsets"]]
    if entry["id"] in archived and not profiling:
        assert canonical(clusters)==canonical(archived[entry["id"]]),entry["id"]
        matched.append(entry["id"])
    submap=cache["map"]
    vectors=cache["emb"]
    raw_spans,logits=cache.get("native",([],np.zeros((0,0),dtype=np.float32)))
    mapped=[]
    for s,e in raw_spans:
        first_word,last_word=submap[s],submap[e]
        mapped.append((tokens[first_word][0],tokens[last_word][1]) if first_word is not None and last_word is not None else None)
    def vector(span):
        idx=[i for i,k in enumerate(submap) if k is not None and tokens[k][1]>span[0] and tokens[k][0]<span[1]]
        return vectors[idx].mean(axis=0) if idx else None
    memo={}
    measured=[]
    for j,(aa,bb) in enumerate(entry["pairs"]):
        if profiling and j not in selected[entry["id"]]:
            continue
        a,b=tuple(aa),tuple(bb)
        for span in (a,b):
            if span not in memo:
                memo[span]=vector(span)
        left,right=memo[a],memo[b]
        proposed=any(a in g and b in g for g in clusters)
        aligned=left is not None and right is not None
        assert aligned or not proposed
        if not aligned:
            left=right=np.zeros(vectors.shape[-1],dtype=np.float32)
        source_indices=[k for k,v in enumerate(mapped) if v==a]
        target_indices=[k for k,v in enumerate(mapped) if v==b]
        direct=[float(logits[k,h]) for k in target_indices for h in source_indices if h<k]
        available=bool(direct)
        score=max(direct,default=0.)
        rivals=[float(logits[k,h]) for k in target_indices for h,v in enumerate(mapped[:k])
                if v is not None and v!=a and v[1]<=b[0]]
        margin=score-max([0.,*rivals]) if available else 0.
        x=np.concatenate((np.abs(left-right),left*right,np.array([score,margin,float(available)],dtype=np.float32)))
        if profiling:
            assert proposed
            measured.append((j,float(expit(x@head_weight+bias))))
            continue
        features.append(x)
        rows.append(dict(id=entry["id"],j=j,proposed=proposed,aligned=aligned,score=score if available else None,margin=margin if available else None))
    if profiling:
        added=perf_counter()-t_post+cache["hooks"]
        assert all(abs(selected[entry["id"]][j]-z)<1e-5 for j,z in measured)
        profile.append(dict(id=entry["id"],proposals=len(measured),added_ms=added*1000,model_ms=times*1000))
    if ix%25==0 or ix+1==len(queries):
        print(ix+1,"/",len(queries),entry["id"],round(times,3),flush=True)
if profiling:
    (out/"cost.json").write_text(json.dumps({"windows":profile,
            "median_added_ms":float(np.median([v["added_ms"] for v in profile])),
            "p95_added_ms":float(np.percentile([v["added_ms"] for v in profile],95)),
            "median_model_ms":float(np.median([v["model_ms"] for v in profile]))},indent=2)+"\n")
    sys.exit(0)
assert set(matched)==set(archived)
np.save(out/"features.npy",np.stack(features).astype(np.float32))
(out/"proposals.json").write_text(json.dumps(rows,separators=(",",":"))+"\n")
(out/"replay-check.json").write_text(json.dumps({"revision":metadata["revision"],"unchanged_prior_predictions":len(matched),
                          "inputs":len(queries),"pairs":len(rows),"dimensions":features[0].shape[0]},indent=2)+"\n")
