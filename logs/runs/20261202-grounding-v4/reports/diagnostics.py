"""Summarize observable failure modes without rescoring from surface names."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[4]
base=root/"build/grounding-v4"
manifest=json.loads((base/"manifest.json").read_text())["splits"]


def summarize(split,path):
    streams=json.loads(path.read_text())["streams"]
    errors=Counter()
    cases=[]
    for doc in manifest[split]:
        s=streams[doc["doc"]]["arms"]["4"]
        for link in s["links"]:
            if link["correct"]:
                continue
            i=link["sentence"]
            target=link["span"]
            gold=[(n,a,b,c) for n,sen in enumerate(doc["sentences"]) for a,b,c in sen["mentions"]]
            cid=next((c for n,a,b,c in gold if n==i and [a,b]==target),None)
            prior=[(n,a,b) for n,a,b,c in gold if c==cid and (n<i or n==i and b<=target[0])]
            if cid is None:
                error="accepted span absent at exact gold offsets"
            elif not prior:
                error="no earlier gold antecedent in the observed window"
            elif not any(any((m["start"],m["end"])==(a,b) for m in s["evidence"][n]["spans"]) for n,a,b in prior):
                error="earlier gold antecedent absent from predicted spans"
            else:
                error="earlier gold span present; accepted identity lacks a clean matching chain"
            errors[error]+=1
            text=doc["sentences"][i]["text"]
            cases.append(dict(document=doc["doc"],sentence=i,span=target,
                              surface=text[slice(*target)],reason=error))
    return {"counts":errors,"errors":cases}


result={k:summarize(k,base/f) for k,f in (("dev","dev-frozen.json"),("locked","locked.json"))}
(base/"error-analysis.json").write_text(json.dumps(result,indent=2)+"\n")
