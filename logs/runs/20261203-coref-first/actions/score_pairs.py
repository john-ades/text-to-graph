import json
from pathlib import Path

root = Path("build/coref-first/pairs")
cases = json.loads((root/"cases.json").read_text())
inputs = {r["id"]:r["parts"] for r in json.loads((root/"inputs.json").read_text())}
out = {}
for arm in ("fcoref","maverick"):
    rows = [json.loads(l) for l in (root/(arm+".jsonl")).read_text().splitlines()]
    assert [v["id"] for v in rows]==[c["id"] for c in cases]
    decisions=[]
    for r,c in zip(rows,cases):
        s=" ".join(inputs[c["id"]])
        exact=any(c["heading"] in g and c["target"] in g for g in r["clusters"])
        decisions.append(dict(id=c["id"],kind=c["kind"],same=c["same"],accepted=exact,
                              sentences=inputs[c["id"]],
                              clusters=[[s[a:b] for a,b in g] for g in r["clusters"]]))
    summary={}
    for k in ["all","same spelling","middle added"]:
        selected=[r for r in decisions if k=="all" or r["kind"]==k]
        positive={r["id"][:-1] for r in selected if r["same"] and r["accepted"]}
        negative={r["id"][:-1] for r in selected if not r["same"] and r["accepted"]}
        summary[k]=dict(positive_links=len(positive),false_links=len(negative),
                        opportunities=len(selected)//2,
                        both_members_correct=len(positive-negative))
    print(arm,summary)
    out[arm]=dict(summary=summary,decisions=decisions)
(root/"scores.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")
