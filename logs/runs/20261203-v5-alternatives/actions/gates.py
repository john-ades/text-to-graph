"""Release decision from adjudicated exact spans and registered source groups."""
import json
from pathlib import Path

root=Path("build/v5-alternatives")
read=lambda p:json.loads(p.read_text())
groups=("shared","validation-stream","dev","locked","fresh","pair-1","pair-2","pair-3")
cards={g:read(root/"review"/g/"scorecard.json") for g in groups}
arms=("4","5","local","alternatives")
sets={"archived":groups[:2],"windows":groups[2:5],"unseen":groups[5:]}
score={}
for dataset,names in sets.items():
    score[dataset]={}
    for arm in arms:
        if not all(arm in cards[g]["arms"] for g in names):
            continue
        records=[cards[g]["arms"][arm] for g in names]
        edges=[(g,b) for g,r in zip(names,records) for b in r["bridges"]]
        distinct=sorted({(g,i) for g,r in zip(names,records) for i in r["distinct_supported_bridges"]})
        right=sum(r["supported"] for r in records)
        totals=sum(r["accepted"] for r in records)
        score[dataset][arm]=dict(supported=right,accepted=totals,precision=right/totals if totals else None,
            lost_vs_v4=sum(len(r["lost_vs_v4"]) for r in records),new_vs_v4=sum(len(r["gained_vs_v4"]) for r in records),
            distinct_supported_bridges=distinct,unique_identities=sorted({k for _,k in distinct}),
            first_bridges=len(edges),unsupported_first_bridges=[dict(group=g,**b) for g,b in edges if b["verdict"]!="same"],
            supported_calendar=sum(b["kind"]=="calendar" and b["verdict"]=="same" for g,b in edges),
            supported_scoped=sum(b["kind"]=="scoped" and b["verdict"]=="same" for g,b in edges))
prior=read(Path("build/identity-v5/smoke/regression.json"))
v4_regression=read(Path("build/grounding-v4/frozen-regression.json"))
native=read(root/"regression.json")
guard={}
for group,rows in native.items():
    old=prior[group]
    assert len(rows)==len(old)
    lost=[]
    for i,(a,b) in enumerate(zip(old,rows)):
        assert all(a.get(k)==b.get(k) for k in ("work","stream","branch","text","target","expected")), (group,i)
        v4=v4_regression[group][i]
        assert all(v4.get(k)==b.get(k) for k in ("work","stream","branch","text","target","expected"))
        if (a["correct"] or v4["correct"]) and not b["correct"]:lost.append(i)
    guard[group]=dict(v4=sum(r["correct"] for r in v4_regression[group]),baseline=sum(r["correct"] for r in old),candidate=sum(r["correct"] for r in rows),total=len(rows),lost=lost)
unseen=score["unseen"]
bridge_sets={arm:set(map(tuple,unseen[arm]["distinct_supported_bridges"])) for arm in arms}
by_entity={arm:set(unseen[arm]["unique_identities"]) for arm in arms}
homonym_lost={}
for group in (*sets["archived"],*sets["unseen"]):
    raw={}
    for arm in ("4","5","alternatives"):
        path=root/("fresh" if group.startswith("pair-") else "dev")/group/(arm+".json")
        if not group.startswith("pair-") and arm in {"4","5"}:
            path=Path("build/identity-v5")/group/("v"+arm+".json")
        raw[arm]=read(path)["homonym_controls"]
    for subset in ("dev","test"):
        positive=lambda a:{(r["stream"],r["text"]) for r in raw[a][subset]["rows"] if r["action"]=="link" and r["actual"]==r["expected"]}
        homonym_lost[group+"/"+subset]=sorted((positive("4")|positive("5"))-positive("alternatives"))
gates=dict(
  namesake_positive_probes_preserved=not any(homonym_lost.values()),
  archived_supported_v4_preserved=score["archived"]["alternatives"]["lost_vs_v4"]==0,
  archived_both_country_bridges={"United_States","United_Kingdom"}<=set(score["archived"]["alternatives"]["unique_identities"]),
  windows_supported_v4_preserved=score["windows"]["alternatives"]["lost_vs_v4"]==0,
  historical_case_nonregression=all(not x["lost"] for x in guard.values()),
  no_wrong_homonym_links=all(v["wrong_links"]==0 for g in (*sets["archived"],*sets["unseen"]) for v in cards[g]["arms"]["alternatives"]["homonyms"].values()),
  six_complete_sources=len({d["source"] for n in sets["unseen"] for d in read(root/n/"cohort.json")})==6,
  unseen_precision_at_least_99_percent=(unseen["alternatives"]["precision"] or 0)>=0.99,
  unseen_supported_v4_preserved=unseen["alternatives"]["lost_vs_v4"]==0,
  no_unsupported_cross_source_acceptances=not unseen["alternatives"]["unsupported_first_bridges"],
  positive_distinct_cross_source_gain=len(bridge_sets["alternatives"])>max(len(bridge_sets[a]) for a in ("4","5")) and bool(bridge_sets["alternatives"]-(bridge_sets["4"]|bridge_sets["5"])),
  gain_in_distinct_entities=len(by_entity["alternatives"])>max(len(by_entity[a]) for a in ("4","5")),
  independent_balanced_400_source_certificate=False)
gates["eligible_for_default"]=all(gates.values())
summary=dict(sets=score,regression=guard,homonym_lost=homonym_lost,thresholds=dict(precision=.99,first_certification_look=400),
    new_bridge_pairs_beyond_both=sorted(bridge_sets["alternatives"]-(bridge_sets["4"]|bridge_sets["5"])),
    new_identities_beyond_both=sorted(by_entity["alternatives"]-(by_entity["4"]|by_entity["5"])),
    blind_reviews={g:cards[g]["review"] for g in groups}, gates=gates)
(root/"release-gates.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(gates,indent=2))
