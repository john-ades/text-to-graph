import json
import os
from pathlib import Path
from uuid import uuid4

run = Path('logs/runs/20261203_151820-memory-retrieval-build/reports')
collection = 'eval-abit-trace-' + uuid4().hex
os.environ['TTG_QDRANT_COLLECTION'] = collection.replace('-', '_')
from text_to_graph.ingestion import ingest_passage
from text_to_graph.retrieval import repository, retrieval_models, search_index
from text_to_graph.retrieval_worker import Worker
from text_to_graph.retrieval_store import FORMAT

repo = repository()
idx = search_index()
models = retrieval_models()
worker = Worker(repo, idx, models)
source = 'maintenance-and-marsh-log'
passages = [
    'The mechanic stopped the pump. She removed its cover. The new seal fit the shaft. The pump passed its pressure test.',
    ' A heron landed beside the marsh. The bird hunted near the reeds. Two egrets circled the water. At dusk the birds left the marsh.',
]
ids = []
source_text = ''
trace = []
cypher = '''MATCH (:TTGRetrievalGeneration {id:$revision,collection:$collection})-[:TTG_USES_BLOCK]->()-[:TTG_RECORD]->(p:TTGEpisodeGroup {record_id:$group})-[e:TTG_EPISODE_CHILD]->(c:TTGRetrievalRecord)
OPTIONAL MATCH (c)-[:TTG_EPISODE_DELTA]->(d:TTGDelta)
RETURN c.record_id AS child,e.ordinal AS ordinal,d.id AS native_delta ORDER BY ordinal'''

def tree_view(revision, rows):
    groups = {r['id']:r for r in rows if r['kind']=='group'}
    episodes = {r['id']:r for r in rows if r['kind']=='episode'}
    roots = set(groups) - {child for g in groups.values() for child in g['children']}
    assert len(roots)==1
    root = roots.pop()
    children = {}
    for gid,g in groups.items():
        found = repo.read(lambda tx: tx.run(cypher, collection=collection, revision=revision,group=gid).data())
        assert [r['ordinal'] for r in found] == list(range(len(g['children'])))
        assert [r['child'] for r in found] == g['children']
        assert all(r['native_delta']==r['child'] if r['child'] in episodes else r['native_delta'] is None for r in found)
        children[gid]=g['children']
    def walk(n):
        if n not in groups:
            return [n]
        return [leaf for child in children[n] for leaf in walk(child)]
    reached=walk(root)
    leaves = [{'delta_id':n,'start':episodes[n]['start'],'end':episodes[n]['end'],'text':episodes[n]['text']} for n in reached]
    for e in leaves:
        assert source_text[e['start']:e['end']]==e['text']
    return {'revision':revision,'root':root,'groups':len(groups),'ordered_children':children,'leaf_coverage':reached,'ordered_leaf_spans':leaves}

for seq, passage in enumerate(passages):
    source_text += passage
    receipt = ingest_passage(repo.store,passage,source,seq,collection,coref=False,dense=False)
    ids.extend(receipt['delta_ids'])
    assert worker.run_once(collection)==1
    revision,records=repo.snapshot(collection)
    observed=tree_view(revision,records)
    assert observed['leaf_coverage']==ids
    trace.append(observed)
old,records=repo.snapshot(collection,trace[0]['revision'])
assert tree_view(old,records)==trace[0]
report={'collection':collection,'physical_index':idx.name,'format':FORMAT,'source':source,'passages':passages,'verified_old_replay':True,'physical_closure_order_matches_ingest':True, 'native_leaf_offsets_match_source':True,'query':cypher,'snapshots':trace}
(run / 'hierarchy.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'leaf_counts':[len(r['leaf_coverage']) for r in trace],'group_counts':[r['groups'] for r in trace],'report':str(run/'hierarchy.json')}),flush=True)
