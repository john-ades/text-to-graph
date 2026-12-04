"""Recompute the semantic scorecard, operating points and the preregistered guards."""
import json
from math import ceil
from pathlib import Path
import sys
sys.path.insert(0,"evaluation/persistence")
from semantic_scorecard import decisions, score, paired_yield
from grounding_scorecard import source_precision

root=Path("build/identity-v5")
v4=Path("build/grounding-v4")
read=lambda path:json.loads(path.read_text())
rounds=[root/"review", root/"final-review"]
items=read(rounds[1]/"items.json")
votes=[]
for name in ("a","b"):
    before=read(rounds[0]/(name+".json"))
    before.update(read(rounds[1]/(name+".json")))
    votes.append(before)
adjudication=rounds[1]/"adjudicated.json"
labels=decisions(items,*votes,read(adjudication) if adjudication.exists() else None)
index=read(rounds[1]/"index.json")
out={"reviewers":"two isolated same-model reviewer sessions, blind to arms, scores and corpus verdicts","review_items":len(items),
     "review_agreement":sum(votes[0][i]["verdict"]==votes[1][i]["verdict"] for i in items),"arms":{},"yield":{}}
for k,rows in index.items():
    split,arm=k.split("/")
    manifest=read(root/"fresh-manifest.json") if split=="fresh" else read(v4/"manifest.json")
    docs=manifest["splits"][split]
    stats=score(rows,labels,docs)
    stats["genres"]={}
    for g in sorted({d["genre"] for d in docs}):
        group=[d for d in docs if d["genre"]==g]
        names={d["doc"] for d in group}
        stats["genres"][g]=score([r for r in rows if r["doc"] in names],labels,group)
    if arm=="4" and split!="fresh":
        source=read(v4/("dev-frozen.json" if split=="dev" else "locked.json"))
    else:
        source=read(root/"frozen"/(split+".json"))
    data=[d["arms"][arm] for d in source["streams"].values()]
    times=sorted(1000*s for a in data for s in a["seconds"])
    stats["writer_median_ms"]=round((times[(len(times)-1)//2]+times[len(times)//2])/2,1)
    stats["writer_p95_ms"]=round(times[ceil(.95*len(times))-1],1)
    stats["quotation_exact"]=sum(l["quotation_correct"] if "quotation_correct" in l else any((m["start"],m["end"])==tuple(l["span"]) and m["exact"] for m in a["evidence"][l["sentence"]]["spans"]) for a in data for l in a["links"])
    out["arms"][k]=stats
    if arm!="4":
        out["yield"][k]=paired_yield(index[split+"/4"],rows,labels)
r=read(root/"smoke/regression.json"); old=read(v4/"frozen-regression.json")
out["regression"]={k:dict(passed=sum(x["correct"] for x in vals),cases=len(vals),lost=sum(a["correct"] and not b["correct"] for a,b in zip(old[k],vals))) for k,vals in r.items()}
oracle=read(root/"frozen/dev.json")["streams"]
out["oracle"]={}
for k in ("5","oracle"):
    opp=[o for d in oracle.values() for o in d["arms"][k]["candidate_opportunities"]]
    links=[l for d in oracle.values() for l in d["arms"][k]["links"]]
    out["oracle"][k]=dict(opportunities=len(opp),in_recorded_options=sum(o["retrieved"] for o in opp),accepted=len(links),exact_correct=sum(l["correct"] for l in links))
out["release"]={"minimum_semantic_precision":.99, "diagnostic_yield_preserved":all(out["yield"][s+"/5"]["preserved"] for s in ("dev","locked","fresh")),
                "fresh_observed_precision_passed":(out["arms"]["fresh/5"]["precision"] or 0)>=.99,"independent_certification_looks":[],"eligible":False}
(root/"scorecard.json").write_text(json.dumps(out,indent=2))
