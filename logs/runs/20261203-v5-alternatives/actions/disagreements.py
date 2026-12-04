import json
import sys
from pathlib import Path
root=Path("build/v5-alternatives/review")
def read(file):
    return json.loads(file.read_text())
for n in sys.argv[1:]:
    folder=root/n
    items=read(folder/"items.json")
    def merged(key):
        return {k:v for stem in ("prior-"+key,key) if (folder/(stem+".json")).exists() for k,v in read(folder/(stem+".json")).items()}
    a,b=merged("a"),merged("b")
    if not items.keys()<=a.keys() or not items.keys()<=b.keys():
        raise ValueError(n+" missing judgments")
    pending={k:v for k,v in items.items() if a[k]["verdict"]!=b[k]["verdict"]}
    (folder/"disagreements.json").write_text(json.dumps(pending,ensure_ascii=False))
    print(n,len(pending),flush=True)
