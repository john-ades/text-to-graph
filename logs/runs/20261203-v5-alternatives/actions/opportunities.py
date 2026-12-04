"""Diagnose the annotated recurring entities after the chronological writer has finished."""
import json
from collections import defaultdict
from pathlib import Path

root=Path("build/v5-alternatives")
out={}
for pair in ("pair-1","pair-2","pair-3"):
    docs=json.loads((root/pair/"cohort.json").read_text())
    ext=[{a["identity"] for s in d["sentences"] for a in s["annotations"]
          if a.get("identity") and a["type"] in {"place","person","organization","object"}} for d in docs]
    recurrent=ext[0]&ext[1]
    pair_out={}
    for arm in ("4","5","local","alternatives"):
        obs=json.loads((root/"fresh"/pair/(arm+".json")).read_text())["observations"]
        identity=defaultdict(set)
        for row in obs:
            a=row["annotation"]
            if a and a.get("identity") in recurrent:
                identity[row["primary"] or row["mention"]].add(a["identity"])
        seen=defaultdict(lambda:defaultdict(set))
        links=defaultdict(list)
        for row in obs:
            if row["primary"]:continue
            d=row["decisions"][0]
            for name in identity[row["mention"]]:
                other={eid for doc,eids in seen[name].items() if doc!=row["doc"] for eid in eids}
                if other:
                    links[name].append(dict(source=row["doc"],sentence=row["sentence"],span=row["span"],surface=row["surface"],
                         action=d["action"],reason=d["reason"],earlier_identity_retrieved=bool(other&set(d["candidates"])),
                         same_canonical_entity=d.get("entity") in other))
                if d.get("entity"):seen[name][row["doc"]].add(d["entity"])
        pair_out[arm]={n:dict(linked=any(r["same_canonical_entity"] for r in links[n]),attempts=links[n],
                              resolved_mentions_by_source={s:len(v) for s,v in seen[n].items()}) for n in sorted(recurrent)}
    out[pair]=pair_out
(root/"annotated-opportunities.json").write_text(json.dumps(out,indent=2))
