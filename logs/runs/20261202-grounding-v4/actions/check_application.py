"""Read-only check of the application database after isolated evaluations."""
from pathlib import Path
import json,os
from urllib.parse import urlparse
from dotenv import dotenv_values
from neo4j import GraphDatabase
cfg={**dotenv_values('.env'),**os.environ}
uri=cfg.get("NEO4J_URI","bolt://127.0.0.1:7687")
assert urlparse(uri).hostname in {"localhost","127.0.0.1","::1"}
assert urlparse(uri).port==7687 and cfg.get("NEO4J_DATABASE","neo4j")=="neo4j"
with GraphDatabase.driver(uri,auth=(cfg.get("NEO4J_USERNAME","neo4j"),cfg["NEO4J_PASSWORD"])) as d:
    with d.session(database="neo4j") as s:
        nodes=s.run("MATCH (n) RETURN count(n)").single()[0]
        constraints=s.run("SHOW CONSTRAINTS YIELD name RETURN name ORDER BY name").value()
        indexes=s.run("SHOW INDEXES YIELD name RETURN name ORDER BY name").value()
assert nodes==0 and not any(n.startswith("nanite_") for n in constraints+indexes)
Path("build/grounding-v4/database-after.json").write_text(json.dumps(dict(database="neo4j",nodes=nodes,constraints=constraints,indexes=indexes),indent=2)+"\n")
print("Application nodes:",nodes)
