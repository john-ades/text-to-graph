import json
from pathlib import Path
o=Path("build/v5-alternatives")
base=Path("build/identity-v5/validation-stream/v5.json")
def signature(path):
    origins,decisions={},{}
    for m in json.loads(path.read_text())["observations"]:
        if m["primary"]:
            continue
        loc=(m["doc"],m["sentence"],*m["span"])
        decision=m["decisions"][0]
        eid=decision.get("entity")
        if eid:
            origins.setdefault(eid,loc)
        decisions[loc]=(decision["action"],origins.get(eid),m["surface"])
    return decisions
before=signature(base)
result={}
for file in sorted((o/"dev/validation-stream").glob("restore-*.json")):
    current=signature(file)
    assert before.keys()==current.keys()
    changed=[dict(doc=loc[0],sentence=loc[1],span=loc[2:],surface=cur[2],before=before[loc][:2],after=cur[:2]) for loc,cur in current.items() if cur!=before[loc]]
    result[file.stem]=dict(changed=changed, accepted_before=sum(v[0]=="link" for v in before.values()),accepted_after=sum(v[0]=="link" for v in current.values()))
(o/"interventions.json").write_text(json.dumps(result,indent=2))
