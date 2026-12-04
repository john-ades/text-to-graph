import argparse,json,sys,logging
from pathlib import Path
sys.path.insert(0,'evaluation/persistence')
from grounding_dev import write
from pruning import frozen_segments
from semantic_stream import replay
from semantic_intervention import RestoreDecision
from text_to_graph.store import configured_store
from text_to_graph.encoders import encoders
import torch
p=argparse.ArgumentParser()
p.add_argument('--dirs',nargs='+',required=True,type=Path)
p.add_argument('--arms',nargs='+',required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args(); torch.set_num_threads(3)
logging.getLogger('neo4j.notifications').setLevel(logging.ERROR)
cfg=configured_store()
for folder in a.dirs:
 docs=json.loads((folder/'cohort.json').read_text()); segs=frozen_segments([{'context':s['text'],'probe':s['text']} for d in docs for s in d['sentences']], folder/'parses.json')
 out=a.out/folder.name;out.mkdir(exist_ok=True,parents=True)
 for arm in a.arms:
    spec={'restore-ship':([13,13,22],[2,180,189]),'restore-paris':([4,0,5],[2,0,13]),'restore-she':([19,0,3],[13,24,29])}.get(arm)
    store=RestoreDecision(cfg.driver,cfg.database,{'doc':'GUM_news_imprisoned','target':spec[0],'antecedent':spec[1]}) if spec else None
    result=replay(docs,segs,'5' if spec else arm,cfg,encoders(),store=store,controls=not spec)
    if spec:assert store.applied
    write(out/(arm+'.json'),result)
cfg.driver.close()
