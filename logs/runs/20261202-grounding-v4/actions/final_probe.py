"""Warm isolated v4 verification against the existing 10k distractor collection."""
import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
from fastapi.testclient import TestClient
from pruning import frozen_segments
from revisions import timing
from text_to_graph.encoders import encoders
from text_to_graph.identity import prepare
from text_to_graph.server import app
from text_to_graph.store import configured_store,key

logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
torch.set_num_threads(3)
base=Path("build/grounding-v4")
assert os.environ["NEO4J_URI"]!="bolt://127.0.0.1:7687"
store=configured_store()
assert store.resolver_version==4
col=json.loads((base/"scale.json").read_text())["collection"]
assert col.startswith("eval-reference-scale-")
clue="Only the cup cracked in that collision."
seg=frozen_segments([{"context":clue,"probe":clue}],Path("build/revisable/parses.json"))[clue]
models=encoders()
sid=key(col,"story")
target=key(key(sid,1),0)
times=[]
with store.session() as s:
    before=s.execute_read(store.read,target)
    expected=s.run("MATCH (e:TTGEntity {collection:$c,kind:'cup'}) RETURN e.id",c=col).single()[0]
    seq=s.run("MATCH (s:TTGSource {id:$sid}) RETURN s.next",sid=sid).single()[0]
    for i in range(6):
        with s.begin_transaction() as tx:
            start=perf_counter()
            pid,_,a,_,_=store.begin(tx,col,"story",seq,clue)
            parsed=replace(seg,start=a,end=a+len(clue))
            history=store.history(tx,sid,seq,0)
            mentions=prepare(parsed,clue,history,models,span_grounded=True,revisable=True)
            did=store.append(tx,col,sid,pid,seq,0,parsed,mentions,raw=clue)
            store.finish(tx,col,sid,pid,seq,1)
            seconds=perf_counter()-start
            assert store.read(tx,target)["mentions"][0]["resolution"]["entity"]==expected
            assert tx.run("MATCH (d:TTGDelta {id:$d}) RETURN d.references_examined",d=did).single()[0]==1
            tx.rollback()
            if i: times.append(seconds)
    assert before==s.execute_read(store.read,target)
with TestClient(app) as client:
    coll="eval-v4-http-"+uuid4().hex
    def post(seq,text):
        resp=client.post("/v2/ingest",json=dict(source_id="manual",collection=coll,sequence=seq,text=text))
        resp.raise_for_status()
        return resp.json()["delta_ids"][0]
    one=post(0,"Mira filed a report.")
    two=post(1,"She amended it.")
    assert post(1,"She amended it.")==two
    def read(d):
        r=client.get("/v2/deltas/"+d); r.raise_for_status(); return r.json()
    prior={m["surface"]:m["decisions"][-1].get("entity") for m in read(one)["mentions"]}
    latest=read(two)
    links={m["surface"]:m["decisions"][-1].get("entity") for m in latest["mentions"]}
    assert prior["Mira"]==links["She"] and prior["report"]==links["it"] and all(links.values())
    assert client.get("/v2/deltas/"+two,params={"as_of":1}).status_code==404
(base/"final-probe.json").write_text(json.dumps(dict(gap=10000,rollback_unchanged=True,
    warm=timing(times),http=dict(resolver=latest["resolver_version"],correct_links=2,
    idempotent_replay=True,before_publication_status=404)),indent=2))
