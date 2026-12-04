from pathlib import Path
from urllib.parse import urlparse
from dotenv import dotenv_values
import os,json
from text_to_graph.store import configured_store
cfg={**dotenv_values('.env'),**os.environ}
assert urlparse(cfg.get('NEO4J_URI','bolt://127.0.0.1')).hostname in ('127.0.0.1','localhost','::1')
store=configured_store()
assert store.database=='neo4j'
with store.session() as s:
    def rows(q): return s.run(q).data()
    cs=set('nanite_memory_'+n+'_id_unique' for n in ('bank','entity','mental_model','unit'))
    ix=set('nanite_memory_'+n+'_idx' for n in ('entity_bank_kind','entity_bank_name','mental_model_bank_key','unit_bank_kind'))
    assert not rows("SHOW TRANSACTIONS YIELD database,currentQuery WHERE database='neo4j' AND NOT currentQuery STARTS WITH 'SHOW TRANSACTIONS' RETURN database")
    before=rows('MATCH (n) RETURN labels(n) AS labels,count(*) AS n')
    assert all(r['labels'] and all(l.startswith('TTG') for l in r['labels']) for r in before),before
    actual_cs=set(s.run('SHOW CONSTRAINTS YIELD name RETURN name').value())
    actual_ix=set(s.run('SHOW INDEXES YIELD name RETURN name').value())
    assert cs<=actual_cs and ix<=actual_ix
    stats=rows('MATCH (n:TTGCollection) RETURN count(n) AS collections')
    s.run('MATCH (n) WHERE size(labels(n))>0 AND all(l IN labels(n) WHERE l STARTS WITH "TTG") CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 3000 ROWS').consume()
    for n in sorted(cs): s.run(f'DROP CONSTRAINT {n}').consume()
    for n in sorted(ix): s.run(f'DROP INDEX {n}').consume()
    after=rows('MATCH (n) RETURN count(n) AS nodes')
    assert after==[{'nodes':0}]
    assert set(s.run('SHOW INDEXES YIELD name RETURN name').value())==actual_ix-cs-ix
    assert set(s.run('SHOW CONSTRAINTS YIELD name RETURN name').value())==actual_cs-cs
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(before=before,stats=stats,after=after,constraints=sorted(cs),indexes=sorted(ix)),indent=2))
    print(stats,after)
store.driver.close()
