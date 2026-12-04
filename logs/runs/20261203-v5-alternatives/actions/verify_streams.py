import json
from pathlib import Path
from text_to_graph.store import configured_store

root=Path('build/v5-alternatives')
record={}
cfg=configured_store()
with cfg.session() as session:
    for pair in ('pair-1','pair-2','pair-3'):
        docs=json.loads((root/pair/'cohort.json').read_text())
        expected={d['doc']:len(d['sentences']) for d in docs}
        record[pair]={}
        for arm in ('4','5','local','alternatives'):
            run=json.loads((root/'fresh'/pair/(arm+'.json')).read_text())
            rows=session.run("""
                MATCH (:TTGCollection {id:$col})-[:TTG_SOURCE]->(s)-[:TTG_PASSAGE]->(p)-[:TTG_DELTA]->(d)
                WHERE s.name IN $names
                RETURN s.name AS doc, count(DISTINCT p) AS passages, count(d) AS deltas,
                  min(p.sequence) AS first,max(p.sequence) AS last,
                  collect(DISTINCT p.complete) AS complete,collect(DISTINCT d.resolver) AS versions
                ORDER BY doc""",col=run['collection'],names=list(expected)).data()
            assert len(rows)==2
            for row in rows:
                n=expected[row['doc']]
                assert (row['passages'],row['deltas'],row['first'],row['last'],row['complete'])==(n,n,0,n-1,[True]),row
                assert row['versions']==[4 if arm=='4' else 5]
            record[pair][arm]=rows
cfg.driver.close()
(root/'committed-streams.json').write_text(json.dumps(record,indent=2))
