import json
from pathlib import Path
from uuid import uuid4
from fastapi.testclient import TestClient
from text_to_graph.server import app

col="eval-alternatives-http-"+uuid4().hex
with TestClient(app) as client:
    def submit(source,text):
        response=client.post("/v2/ingest",json={"text":text,"source_id":source,"sequence":0,"collection":col})
        response.raise_for_status()
        return response.json()["delta_ids"][0]
    first=submit("geography","The United Kingdom is a country in Europe.")
    text="She moved to the United Kingdom."
    later=submit("diary",text)
    assert later==submit("diary",text)
    assert client.get(f"/v2/deltas/{later}?as_of=1").status_code==404
    delta=client.get(f"/v2/deltas/{later}?as_of=2").json()
    Path("build/v5-alternatives/http-observed.json").write_text(json.dumps(dict(collection=col,first=first,later=later,delta=delta)))
    assert delta["resolver_policy"]=="alternatives" and delta["segment"]["status"]=="ok"
    mention=next(m for m in delta["mentions"] if m["surface"]=="United Kingdom" and not m.get("primary_id"))
    decision=mention["decisions"][0]
    assert decision["action"]=="link",decision
    v=decision["verification"]
    assert v["verdict"]=="supported" and v["scope"]=="cross_source"
    w=v["witness"];prior=client.get(f"/v2/deltas/{first}?as_of=1").json()
    assert w["delta"]==first and prior["text"][w["start"]-prior["segment"]["start"]:w["end"]-prior["segment"]["start"]]=="United Kingdom"
    Path("build/v5-alternatives/http.json").write_text(json.dumps(dict(policy=delta["resolver_policy"],source=prior["text"],target=text,witness=v["witness"],evidence=v["reason"],receipt_retry=True,historical_cutoff=404),indent=2))
