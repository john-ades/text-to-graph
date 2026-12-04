"""Live public-interface smoke check against the isolated acceptance database."""
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener
from time import monotonic, sleep
from uuid import uuid4
import json
import os
import subprocess
import traceback

from neo4j import GraphDatabase

run = Path(__file__).resolve().parent.parent
out = run / 'reports/live-interfaces.json'
suffix = uuid4().hex[:10]
scope = 'live-interfaces-' + suffix
physical = 'ttg_interfaces_' + suffix
port = 18795
base = f'http://127.0.0.1:{port}'
source = 'kiln-log'
passage = 'The kiln cooled. The glaze cracked.'
query = 'The glaze cracked.'
env = {**os.environ, 'TTG_INDEXER_ENABLED': '0', 'TTG_RESOLVER_VERSION': '1',
       'NEO4J_URI': 'bolt://127.0.0.1:18787', 'NEO4J_DATABASE': 'neo4j',
       'NEO4J_USERNAME': 'neo4j', 'NEO4J_PASSWORD': 'auth-disabled-local-test',
       'TTG_QDRANT_URL': 'http://127.0.0.1:6333', 'TTG_QDRANT_COLLECTION': physical,
       'HF_HUB_OFFLINE': '1', 'TEXT_TO_GRAPH_DEVICE': 'cpu', 'TOKENIZERS_PARALLELISM': 'false'}
client = build_opener(ProxyHandler({}))
cli = Path('.venv/bin').resolve()
receipt = {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
           'collection': scope, 'qdrant_collection': physical,
           'interfaces': {'http': base, 'bolt': env['NEO4J_URI'], 'qdrant': env['TTG_QDRANT_URL']},
           'observations': {}}
children = {}


def save(label, value):
    receipt['observations'][label] = value
    out.write_text(json.dumps(receipt, indent=2) + '\n')
    print(label, flush=True)


def start(name, command):
    with (run / f'actions/interfaces-{name}.log').open('a', buffering=1) as stream:
        child = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    children[name] = child
    return child


def stop(name):
    child = children.pop(name, None)
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)


def req(route, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(base + route, headers={'Content-Type': 'application/json'}, data=data)
    with client.open(request, timeout=240) as res:
        return json.load(res)


def progress():
    return req('/v2/index/progress?collection=' + scope)


def search(text=query, kind='fact'):
    return req('/v2/search', {'text': text, 'collection': scope, 'k': 8, 'kinds': [kind]})


def public_cli(*args):
    stdout = subprocess.check_output(
        [str(cli/'text-to-graph'), '--port', str(port), '--collection', scope, *args],
        env=env, text=True, timeout=240)
    return json.loads(stdout)


def watch():
    return start('worker', [str(cli/'text-to-graph-indexer'), '--interval', '0.5', '--collection', scope])


def published(prev):
    begin = monotonic()
    while monotonic() - begin < 180:
        if children['worker'].poll() is not None:
            raise RuntimeError('Worker exited unexpectedly')
        state = progress()
        if state['last_error']:
            raise RuntimeError(state['last_error'])
        if state['revision'] not in (None, prev) and not state['pending']:
            return {**state, 'wait_seconds': round(monotonic() - begin, 3)}
        sleep(0.5)
    raise RuntimeError(f'No publication since {prev}; latest progress was {state!r}')


def procedure(text):
    q = search(text, kind='procedure')
    return q['indexed_revision'], [
        {k: h[k] for k in ('id', 'kind', 'procedure_id', 'body', 'steps')} for h in q['results']
    ]


try:
    server = start('http', [str(cli/'text-to-graph-server'), '--port', str(port)])
    deadline = monotonic() + 40
    while True:
        if server.poll() is not None or monotonic() > deadline:
            raise RuntimeError('Acceptance HTTP server failed to start')
        try:
            health = req('/health')
            assert health['checkpoint_installed']
            break
        except OSError:
            sleep(0.3)
    save('server', health)
    with GraphDatabase.driver(env['NEO4J_URI'], auth=('neo4j', env['NEO4J_PASSWORD'])) as driver:
        def write(cypher, **kwargs):
            records, _, _ = driver.execute_query(cypher, c=scope, database_='neo4j', **kwargs)
            return [r.data() for r in records]

        assert progress()['revision'] is None
        ing = public_cli('--ingest', '--source-id', source, passage)
        assert len(ing['delta_ids']) == 2
        deltas = [req('/v2/deltas/' + did) for did in ing['delta_ids']]
        assert all(d['collection'] == scope and d['source_id'] == source for d in deltas)
        assert [d['text'] for d in deltas] == ['The kiln cooled.', query]
        save('cli_ingestion_http_deltas', {'receipt': ing,
             'source': passage, 'sentences': [d['text'] for d in deltas]})
        pending, empty = progress(), search()
        assert pending['pending'] and pending['pending_sources'] == [source]
        assert pending['indexed_order'] == 0 and pending['latest_order'] == 2
        assert empty['indexed_revision'] is None and not empty['results']
        save('before_worker', {'progress': pending, 'search_count': len(empty['results'])})

        watch()
        first = published(None)
        http = search()
        remote = public_cli('--search', '--kind', 'fact', '--k', '8', query)
        assert remote == http and http['indexed_revision'] == first['revision']
        observed = [h for h in http['results'] if h['match_status'] == 'supported'
                    and any(e['delta_id'] == ing['delta_ids'][1] for e in h['evidence'])]
        assert observed
        e = observed[0]['evidence'][0]
        assert passage[e['start']:e['end']] == query == e['text']
        assert all(http['diagnostics']['seeds'][k] for k in ('sparse', 'dense', 'colbert'))
        group = search(kind='group')['results']
        assert len(group) == 1 and group[0]['leaf_count'] == 2 and len(group[0]['children']) == 2
        save('published_cli_http_agreement', {'progress': first, 'query': query,
             'same_complete_json': True, 'supported_fact': observed[0]['id'], 'evidence': e,
             'seeds_per_lane': {k: len(v) for k,v in http['diagnostics']['seeds'].items()},
             'group': {k: group[0][k] for k in ('id','children','leaf_count','start','end')}})

        stop('worker')
        proc = 'kiln-check'
        old = 'Inspect the glaze for cracks.'
        new = 'Photograph the glaze and record the temperature.'
        write('CREATE (p:Procedure {collection:$c,id:$id,name:$name,text:$body,steps:$steps})',
              id=proc, name='Inspect the glaze', body=old, steps=['Inspect the glaze.'])
        pending = progress()
        assert pending['procedures_changed'] and pending['revision'] == first['revision']
        assert procedure(old) == (first['revision'], [])
        save('create_pending', pending)
        watch()
        second = published(first['revision'])
        r, p = procedure(old)
        assert r == second['revision'] and len(p) == 1 and p[0]['body'] == old
        save('procedure_created', {'progress': second, 'result': p[0]})

        stop('worker')
        edited = write('MATCH (p:Procedure {collection:$c,id:$id}) SET p.text=$body,p.steps=$steps RETURN p.id AS id',
              id=proc, body=new, steps=['Photograph the glaze.', 'Record the temperature.'])
        assert edited == [{'id': proc}]
        pending = progress()
        assert pending['procedures_changed'] and pending['revision'] == second['revision']
        assert procedure(old) == (second['revision'], p)
        save('stale_publication_while_edit_pending', {'progress': pending, 'served': p[0]})
        watch()
        third = published(second['revision'])
        r, changed = procedure(new)
        assert r == third['revision'] and len(changed) == 1 and changed[0]['body'] == new
        assert changed[0]['id'] == p[0]['id'] and len(changed[0]['steps']) == 2
        save('procedure_edited', {'progress': third, 'result': changed[0]})

        deleted = write('MATCH (p:Procedure {collection:$c,id:$id}) WITH p, p.id AS id DELETE p RETURN id',
                        id=proc)
        assert deleted == [{'id': proc}]
        fourth = published(third['revision'])
        assert procedure(new) == (fourth['revision'], [])
        assert search()['results']
        save('procedure_deleted_by_running_watcher', {'progress': fourth, 'procedure_count': 0,
                                                     'source_facts_still_present': True})
        receipt['status'] = 'passed'
except BaseException:
    receipt['status'] = 'failed'
    receipt['failure'] = traceback.format_exc()
    raise
finally:
    for name in list(children):
        stop(name)
    receipt['owned_http_and_worker_stopped'] = not children
    receipt['finished_utc'] = datetime.now(timezone.utc).isoformat()
    out.write_text(json.dumps(receipt, indent=2) + '\n')
