import json,logging
from uuid import uuid4
from pathlib import Path
import sys
sys.path.insert(0,"evaluation/persistence")
from compare import replay, metrics
from text_to_graph.store import Store,configured_store
from text_to_graph.encoders import encoders
import torch
torch.set_num_threads(3)
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
data=json.loads(Path("evaluation/persistence/streams.json").read_text())
cfg=configured_store();store=Store(cfg.driver,cfg.database);store.resolver_version=5;store.v5_policy="alternatives"
out={}
for split in ("dev","test"):
 rows=replay(store,encoders(),[r for r in data if r["split"]==split],"dense",None,None,collection="eval-occupation-"+uuid4().hex)
 out[split]={"metrics":metrics(rows),"rows":rows}
 print(split,out[split]["metrics"],flush=True)
Path("build/v5-alternatives/occupation-controls.json").write_text(json.dumps(out))
cfg.driver.close()
