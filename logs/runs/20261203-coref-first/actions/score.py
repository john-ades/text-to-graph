import itertools
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

root = Path("build/coref-first")
cases = json.loads((root/"cases.json").read_text())
arms = ["fcoref","lingmess","maverick","maverick-boundaries","stanza"]
pronouns = set("i me my mine myself you your yours he him his she her hers they them their theirs we us our ours himself herself themselves".split())

def last_token(text, span):
    start,end = span
    tokens = list(re.finditer(r"[^\W_]+(?:['’\-][^\W_]+)*",text[start:end]))
    return (start+tokens[-1].start(),start+tokens[-1].end())

def metrics(counts):
    tp,fp,fn = (counts.get(key,0) for key in ("tp","fp","fn"))
    return dict(tp=tp,fp=fp,fn=fn,tn=counts.get("tn",0),
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)

score = {}
audit = []
for arm in arms:
    rows = [json.loads(s) for s in (root/(arm+".jsonl")).read_text().splitlines()]
    assert [r["id"] for r in rows] == [r["id"] for r in cases]
    summaries = {}
    general = Counter()
    by_target = {"pronoun":Counter(),"other":Counter()}
    positives = set()
    mistakes = set()
    reference = None
    for row,case in zip(rows,cases):
        parts = case["parts"]
        text = " ".join(parts)
        group = case["group"]
        clusters = [[tuple(v) for v in g] for g in row["clusters"]]
        for j,p in enumerate(case["pairs"]):
            a,b = tuple(p["a"]),tuple(p["b"])
            exact = any(a in g and b in g for g in clusters)
            key = case["id"] + "/" + str(j)
            if group == "general":
                count_as = ("tp" if p["same"] else "fp") if exact else ("fn" if p["same"] else "tn")
                general[count_as] += 1
                by_target["pronoun" if text[slice(*b)].lower() in pronouns else "other"][count_as] += 1
                if exact:
                    bucket = positives if p["same"] else mistakes
                    bucket.add(key)
                    audit.append(dict(arm=arm,id=key,group=group,same=p["same"],a=text[slice(*a)],b=text[slice(*b)],parts=parts))
                continue
            hits = []
            head1,head2 = last_token(text,a), last_token(text,b)
            cutoff = len(" ".join(parts[:-1]))+1
            for cluster in clusters:
                for (u,v),(w,z) in itertools.permutations(cluster,2):
                    if (v <= len(parts[0]) and cutoff <= w and
                        u <= head1[0] < head1[1] <= v and w <= head2[0] < head2[1] <= z):
                        hits.append((text[u:v],text[w:z]))
            bucket = summaries.setdefault(group,dict(exact=0,anchored=0,n=0))
            bucket["n"] += 1
            bucket["exact"] += int(exact)
            bucket["anchored"] += bool(hits)
            inspected = dict(arm=arm,id=key,group=group,same=p["same"],exact=exact,
                             anchored=bool(hits),hits=hits,parts=parts)
            audit.append(inspected)
            if group == "focal":
                reference = {**inspected,"clusters":[[text[slice(*v)] for v in g] for g in clusters]}
    score[arm] = dict(targeted=summaries, focal=reference,general=metrics(general),
                      by_target={k:metrics(v) for k,v in by_target.items()},
                      supported_pairs=sorted(positives), wrong_pairs=sorted(mistakes),
                      median_seconds=median(r["seconds"] for r in rows[1:]))
for arm,data in score.items():
    for kind in ["supported_pairs","wrong_pairs"]:
        ref = set(score["fcoref"][kind])
        cur = set(data[kind])
        data["gained_"+kind] = sorted(cur-ref)
        data["lost_"+kind] = sorted(ref-cur)
    print(arm,data["targeted"],data["general"],"seconds",round(data["median_seconds"],3))
(root/"scores.json").write_text(json.dumps(score,ensure_ascii=False,indent=2)+"\n")
(root/"scored-pairs.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n")
