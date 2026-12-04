from pathlib import Path
import json,sys
sys.path.insert(0,'evaluation/persistence')
from semantic_scorecard import decisions

root=Path('build/identity-v5')
trial=root/'name-trial'
read=lambda path:json.loads(path.read_text())
items=read(trial/'review/all.json')
votes=[]
for name in ('a','b'):
    merged={}
    for d in ('review','final-review','shared/review','name-trial/review'):
        f=root/d/(name+'.json')
        if f.exists():merged.update(read(f))
    votes.append({k:merged[k] for k in items})
labels=decisions(items,*votes)
idx=read(trial/'review/index.json');out={}
for s,rows in idx.items():
    old=read(root/'shared/review/index.json')['4'] if s=='shared' else read(root/'final-review/index.json')[s+'/4']
    base={};base2={}
    for n in ('review','final-review','shared/review'):
        base.update(read(root/n/'a.json'));base2.update(read(root/n/'b.json'))
    assert all(base[r['item']]['verdict']==base2[r['item']]['verdict'] for r in old)
    def key(r):return (r['doc'],r['sentence'],*r.get('head',r['span']))
    before={key(r) for r in old if base[r['item']]['verdict']=='same'}
    after={key(r) for r in rows if labels[r['item']]=='same'}
    out[s]=dict(accepted=len(rows),correct=sum(labels[r['item']]=='same' for r in rows),lost=sorted(before-after),gained=sorted(after-before))
out['homonyms']={s:x['metrics'] for s,x in read(trial/'stream.json')['homonym_controls'].items()}
out['new_blind_items']=len(read(trial/'review/new-items.json'))
(trial/'scorecard.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
