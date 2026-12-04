"""Replay the lead through the writer's actual mention preparation, before graph resolution."""
import json
import sys
from pathlib import Path

sys.path.insert(0,"evaluation/persistence")
from pruning import frozen_segments
from text_to_graph.identity import prepare

root = Path("build/coref-first")
case = next(r for r in json.loads((root/"inputs.json").read_text()) if r["id"]=="bio-dvorak")
title, lead = case["parts"]
previous = Path("build/v5-alternatives")
receipts = json.loads((previous/"fresh/pair-1/alternatives.json").read_text())["observations"]
old = [r for r in receipts if r["doc"]=="GUM_bio_dvorak" and r["sentence"]==0]
primary = next(r["mention"] for r in old if r["primary"] is None)
history = [{"text":title, "mentions":[{"id":r["primary"] or r["mention"],
             "start":r["span"][0],"end":r["span"][1],"kind":"person"} for r in old]}]
segments = frozen_segments([{"context":title,"probe":lead}],previous/"pair-1/parses.json")

class Replay:
    def __init__(self,groups):
        self.groups = groups
    def short_clusters(self,text):
        assert text == title+" "+lead
        return self.groups

out = {}
for arm in ["fcoref","lingmess","maverick","maverick-boundaries","stanza"]:
    rows = [json.loads(line) for line in (root/(arm+".jsonl")).read_text().splitlines()]
    row = next(r for r in rows if r["id"]==case["id"])
    mentions = prepare(segments[lead],lead,history,Replay(row["clusters"]),
                       dense=False,revisable=True,span_grounded=True,
                       verify=True,select_phrase=True,alternatives=True)
    m = next(m for m in mentions if m.start==0 and m.surface=="Antonín Leopold Dvořák" and not m.variant)
    out[arm] = {"lead":m.surface,"span":[m.start,m.end],"prior_title_id":primary,
                "antecedents":m.antecedents,"sole_antecedent_is_heading":m.antecedents==[primary]}
    print(arm,out[arm]["sole_antecedent_is_heading"],m.antecedents)
(root/"writer-input.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
