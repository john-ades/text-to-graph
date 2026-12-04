import json
from pathlib import Path
from uuid import uuid4
from fastapi.testclient import TestClient
from text_to_graph.server import app

collection="eval-certified-http-"+uuid4().hex
with TestClient(app) as client:
    def put(source,text):
        r=client.post("/v2/ingest",json={"collection":collection,"source_id":source,"sequence":0,"text":text})
        r.raise_for_status()
        return r.json()["delta_ids"][0]
    first=put("crew-register","Ariadne [crew:R1] arrived.")
    text="Nora [crew:R1] returned."
    second=put("travel-log",text)
    assert second==put("travel-log",text)
    assert client.get(f"/v2/deltas/{second}?as_of=1").status_code==404
    d=client.get(f"/v2/deltas/{second}?as_of=2").json()
    assert d["resolver_version"]==5 and d["segment"]["status"]=="ok",d
    m=next(m for m in d["mentions"] if m["identifier"]=="R1")
    audit=m["decisions"][0]["verification"]
    assert audit["scope"]=="cross_source" and audit["verdict"]=="supported"
    w=audit["witness"];original=client.get(f"/v2/deltas/{w['delta']}?as_of=1").json()
    assert w["delta"]==first and original["text"][w["start"]:w["end"]]=="Ariadne"
    Path("build/identity-v5/http.json").write_text(json.dumps({"collection":collection,"first":first,"second":second,"quotation":m["quotation"],"verification":audit,"retry_equal":True,"cutoff_before_publication":404},indent=2))
