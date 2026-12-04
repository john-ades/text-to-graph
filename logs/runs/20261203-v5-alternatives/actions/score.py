"""Paired decisions and first cross-source bridges, scored on complete blinded clusters."""
import argparse
import json
import re
import sys
from pathlib import Path
from collections import Counter
from itertools import zip_longest

sys.path.insert(0,"evaluation/persistence")
from semantic_scorecard import decisions
from semantic_propagation import summarize

root = Path("build/v5-alternatives")
base = Path("build/identity-v5")
groups = ["shared","validation-stream","dev","locked","fresh","pair-1","pair-2","pair-3"]

def read(path):
    return json.loads(path.read_text())

def votes(d, name):
    return {k:v for fn in ["prior-"+name, name] if (d/(fn+".json")).exists() for k,v in read(d/(fn+".json")).items()}

def refs(sentence, span):
    def matches(row):
        p,q = row["span"]
        return (p,q)==tuple(span)
    exact = {a["identity"] for a in sentence["annotations"] if a["identity"] and matches(a)}
    if exact:
        return exact
    start,end = span
    return {a["identity"] for a in sentence["annotations"] if a["identity"] and
            a["span"][0]<=start and end<=a["span"][1]}

def bridge(item, timeline, decision):
    order,start,end=item["target"]
    doc,sent=timeline[order]
    earlier=item["prior_mentions_of_proposed_entity"]
    if any(timeline[n][0]==doc for n,_,_ in earlier):
        return None
    surface=sent["text"][start:end]
    possible=refs(sent,[start,end])
    previous=set().union(*(refs(timeline[n][1],[a,b]) for n,a,b in earlier))
    common=sorted(possible & previous)
    verified=decision.get("verification") or {}
    method=decision["reason"]
    form=verified.get("target_reading",{}).get("form","")
    calendrical=(form.startswith("calendar-") or any(a["type"]=="time" and a["span"][0]<=start and end<=a["span"][1] for a in sent["annotations"]) or
        bool(re.fullmatch(r"[ ,]*(?:(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|January|February|March|April|May|June|July|August|September|October|November|December)\b[A-Za-z0-9, ]*|(?:19|20)\d{2})",surface,re.I)))
    identity=common[0] if len(common)==1 else "text/"+surface.casefold().strip(" ,.")
    return dict(target=surface,doc=doc,identity=identity,shared_annotation=common,
                kind="scoped" if method=="scoped identifier" else "calendar" if calendrical else "entity",
                prefix_members=earlier, method=method)

def score(group):
    d=root/"review"/group
    items=read(d/"items.json")
    indices=read(d/"index.json")
    a,b=[votes(d,x) for x in ("a","b")]
    ad=read(d/"adjudicated.json") if (d/"adjudicated.json").exists() else {}
    labels=decisions(items,*[{k:v[k] for k in items} for v in (a,b)],ad)
    split=group in {"dev","locked","fresh"}
    new=group.startswith("pair-")
    if not split:
        folder=(root if new else base)/group
        docs=read(folder/"cohort.json")
        timeline=[(d["doc"],s) for row in zip_longest(*(d["sentences"] for d in docs)) for d,s in zip(docs,row) if s]
    scored={}
    protected={}
    for arm,rows in indices.items():
        result={}
        if not split:
            path=(root/("fresh" if new else "dev")/group/(arm+".json") if new or arm in {"alternatives","local"} else folder/("v"+arm+".json"))
            raw=read(path)
            obs={(r["doc"],r["sentence"],*r["span"]):r for r in raw["observations"] if not r["primary"]}
            result.update(clusters={t:summarize(raw,final=t=="final") for t in ("initial","final")},
                          homonyms={k:v["metrics"] for k,v in raw["homonym_controls"].items()})
        eligible=set()
        errors=[]
        bridges=[]
        per_doc=Counter()
        for r in rows:
            item=items[r["item"]]
            loc=(r["doc"],r["sentence"],*r["span"])
            key=(r["doc"],r["sentence"],*r.get("head",r["span"]))
            verdict=labels[r["item"]]
            if verdict=="same":
                eligible.add(key)
                per_doc[r["doc"]]+=1
            else:
                errors.append(dict(target=loc,item=r["item"],verdict=verdict,rationale=(ad.get(r["item"]) or a[r["item"]]).get("rationale")))
            if not split:
                initial=obs[loc]["decisions"][0]
                if verdict!="same":
                    errors[-1].update(surface=obs[loc]["surface"], method=(initial.get("verification") or {}).get("reason",initial["reason"]),entity=initial["entity"])
                cross=bridge(item,timeline,initial)
                if cross:
                    bridges.append(dict(**cross,verdict=verdict,item=r["item"],span=loc))
        result.update(accepted=len(rows),supported=sum(per_doc.values()),precision=sum(per_doc.values())/len(rows) if rows else None,errors=errors,
                      supported_per_source=dict(per_doc),bridges=bridges,
                      distinct_supported_bridges=sorted({r["identity"] for r in bridges if r["verdict"]=="same" and r["kind"]=="entity"}))
        scored[arm]=result
        protected[arm]=eligible
    for name in scored:
        scored[name]["lost_vs_v4"]=sorted(protected["4"]-protected[name])
        scored[name]["gained_vs_v4"]=sorted(protected[name]-protected["4"])
    return dict(arms=scored,review=dict(unique=len(items),agreements=sum(a[k]["verdict"]==b[k]["verdict"] for k in items),adjudicated=list(ad)))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("groups",nargs="*",default=groups)
    args=p.parse_args()
    for g in args.groups:
        out=score(g)
        (root/"review"/g/"scorecard.json").write_text(json.dumps(out,indent=2))
        print(g,{k:(v["supported"],v["accepted"],len(v["lost_vs_v4"]),v["distinct_supported_bridges"]) for k,v in out["arms"].items()})
