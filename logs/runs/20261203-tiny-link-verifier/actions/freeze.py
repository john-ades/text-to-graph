import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "evaluation/persistence")
from grounding_corpus import gum_sentence

out = Path("build/tiny-link-verifier")
prior = Path("build/coref-first")
historic = json.loads((prior/"cases.json").read_text())
used = {row["source"] for row in historic if row.get("source")}
cases = []
for h in historic:
    cases.append(dict(id=h["id"], group="prior-"+h["group"], split="history",
                      source=h["source"] or h["id"], parts=h["parts"], pairs=h["pairs"]))
old_inputs = {r["id"]:r["parts"] for r in json.loads((prior/"pairs/inputs.json").read_text())}
for row in json.loads((prior/"pairs/cases.json").read_text()):
    cases.append(dict(id=row["id"],group="prior-matched",split="history",source=row["id"][:-2],
                      parts=old_inputs[row["id"]],pairs=[dict(a=row["heading"],b=row["target"],same=row["same"])]))

def rank(key):
    return hashlib.sha256(("tiny-gate-v1|"+key).encode()).hexdigest()

# One two-sentence window per source, including both difficult negative and
# positive person pairs where the natural annotations supply them.
available = {}
corpus = json.loads(Path("build/grounding-v4/manifest.json").read_text())["inputs"]
for filename,digest in corpus.items():
    raw=Path(filename).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    for doc in re.split(r"(?=^# newdoc id = )",raw.decode(),flags=re.M):
        if not doc.startswith("# newdoc"):
            continue
        name=doc.splitlines()[0].split()[-1]
        src=re.search(r"^# meta::sourceURL = (.+)$",doc,re.M)
        source=src[1] if src else name
        if source in used:
            continue
        sents=[gum_sentence(b) for b in doc.split("\n\n") if re.search(r"^# text = ",b,re.M)]
        windows=[]
        for i,(p,q) in enumerate(itertools.pairwise(sents)):
            if not p or not q or not 6 <= len((p["text"]+" "+q["text"]).split()) <= 65:
                continue
            a=[v for v in p["annotations"] if v["type"]=="person"]
            b=[v for v in q["annotations"] if v["type"]=="person"]
            off=len(p["text"])+1
            pairs={}
            for u,v in itertools.product(a,b):
                k=(tuple(u["span"]),tuple(x+off for x in v["span"]))
                same=u["chain"]==v["chain"]
                if k in pairs:
                    assert pairs[k]["same"]==same
                pairs[k]=dict(a=k[0],b=k[1],same=same)
            if not (1 <= len(pairs) <= 30 and any(x["same"] for x in pairs.values())):
                continue
            key=f"natural-{name}-{i}"
            windows.append((all(x["same"] for x in pairs.values()),rank(key),dict(
                id=key,group="natural",source=source,parts=[p["text"],q["text"]],pairs=list(pairs.values()))))
        if windows:
            best=min(windows,key=lambda x:x[:2])
            if source not in available or best[:2]<available[source][:2]:
                available[source]=best
ordered=sorted(available,key=rank)
assert len(ordered)>=98
for i,src in enumerate(ordered[:100]):
    c=available[src][2]
    c["split"]="train" if i<56 else ("cal" if i<76 else "test")
    cases.append(c)

# Each training/calibration template has matched same-person and different-person
# continuations, held together by family. Names never cross splits.
def add(key, split, label, names, tup):
    first,full=names
    prev,yes,no=tup
    for same,sec in ((True,yes),(False,no)):
        parts=[v.format(a=first,b=full) for v in [prev,sec]]
        i=parts[0].index(first)
        j=len(parts[0])+1+parts[1].index(full)
        assert parts[0].count(first)==1 and parts[1].count(full)==1
        cases.append(dict(id=key+("-y" if same else "-n"),group=label,source=key,split=split,
                parts=parts,pairs=[dict(a=[i,i+len(first)],b=[j,j+len(full)],same=same)]))

train_templates=[
    ("{a} organized the show.","{b} personally organized it, according to the program.","{b} was a visitor who shook the organizer's hand."),
    ("{a} served in the town council.","{b} was the name the councillor used for all official correspondence.","{b} served alongside that councillor and was her cousin."),
    ("{a} signed the will.","{b} confirmed having signed the will in person.","{b} witnessed the signature and was a separate individual."),
    ("The article profiles {a}.","{b} is the full name of the person profiled.","{b} was a second person mentioned in the article, the subject's father."),
    ("{a} taught mathematics.","{b} taught the same class under that longer form of the name.","{b} was the mathematician's daughter, a historian."),
    ("{a} performed the solo.","{b} took a bow after the solo.","{b} was a namesake in the audience who applauded the soloist."),
]
val_templates=[
    ("{a} carved the sign.","{b} later restored the same sign, which she had carved.","{b} bought it from the carver, who was a different woman."),
    ("{a} was the defendant.","{b} entered a plea in that case as the defendant.","{b} was his lawyer, a namesake who defended him."),
    ("{a} edited the newspaper.","{b} signed the editorials with that version of the editor's name.","{b} wrote to the editor, her aunt, to complain."),
    ("{a} discovered the comet.","{b} described making the discovery under that name.","{b} was the discoverer's grandfather and died before the sighting."),
]
names_train=[("Maren Vogel","Maren Vogel"),("Alba Ríos","Alba Fernanda Ríos"),("Hollis Kane","Hollis Kane"),("Amir Basri","Amir Nabil Basri")]
names_val=[("Ella Pace","Ella Pace"),("Isaac Moon","Isaac Henry Moon"),("Mina Lal","Mina Lal"),("Cora Diaz","Cora Luz Diaz")]
for split,templates,names in [("train",train_templates,names_train),("cal",val_templates,names_val)]:
    for i,t in enumerate(templates):
        for j,n in enumerate(names):
            add(f"authored-{split}-{i}-{j}",split,"authored",n,t)

# Prospective stress cases use distinct people and independently written wording,
# including indirect separations and misleading contradiction words in some positives.
new=[
    ("Aisha King","Aisha King","{a} handed out the bibs.","{b} then ran the race herself, still wearing the organizer's badge.","{b} received a bib from the organizer, with whom she shared a name."),
    ("Jonas Ward","Jonas Emil Ward","{a} was the photographer.","{b} is how the photographer is credited on the original negative.","{b} appears beside the photographer in a family portrait of the two men."),
    ("Milo Penn","Milo Penn","{a} kept the till.","{b} closed it and signed the receipt as the cashier.","{b} stood across the counter from the cashier, his twin."),
    ("Ada Fox","Ada Louise Fox","{a} is the woman identified in the caption.","{b} is that very woman, despite an erroneous rumor that she had a namesake.","{b} posed next to the captioned woman at their class reunion."),
    ("Hana Ko","Hana Ko","{a} ran for parliament.","{b} withdrew that candidacy a week later.","{b} ran against the candidate, and both names appeared on the ballot."),
    ("Pedro Alves","Pedro João Alves","{a} sailed from Lisbon.","{b} recorded his own departure from Lisbon in his logbook.","{b} stayed ashore to wave farewell to his brother on the ship."),
    ("Alina Beck","Alina Beck","{a} translated the poem.","{b} later corrected a line in her own translation.","{b} interviewed the translator for an article about people with identical names."),
    ("Iris Lowell","Iris June Lowell","{a} designed the garden.","{b} was the designer herself, as the signed plan confirms.","{b} commissioned the garden from the designer, her niece."),
    ("Dario Sena","Dario Sena","{a} was elected treasurer.","{b} was referring to himself when he announced the treasurer's election.","{b} congratulated the new treasurer and asked him for an autograph."),
    ("Rosa Vega","Rosa Pilar Vega","{a} stitched the quilt.","{b} signed the quilt she had stitched.","{b} inherited it from the quiltmaker, her great-aunt."),
    ("Esme Gray","Esme Gray","{a} played the lead.","{b} returned to the role she had originated.","{b} appeared opposite the lead, and the two actors shared a dressing room."),
    ("Tomas Serra","Tomas Miguel Serra","{a} is the author.","{b} was the author's legal name, although some had thought them two people.","{b} is listed immediately below the author as the second signatory."),
]
for i,(a,b,*t) in enumerate(new):
    add(f"fresh-{i+1:02d}","test","fresh-matched",(a,b),t)

assert len({r["id"] for r in cases})==len(cases)
for a,b in itertools.combinations(["train","cal","test","history"],2):
    assert {r["source"] for r in cases if r["split"]==a}.isdisjoint(r["source"] for r in cases if r["split"]==b)
for row in cases:
    n=len(" ".join(row["parts"]))
    assert all(0<=p["a"][0]<p["a"][1]<=p["b"][0]<p["b"][1]<=n for p in row["pairs"])
queries=[dict(id=c["id"],parts=c["parts"],pairs=[(p["a"],p["b"]) for p in c["pairs"]]) for c in cases]
for name,data in [("inputs",queries),("labels",cases)]:
    payload=(json.dumps(data,ensure_ascii=False,indent=2)+"\n").encode()
    (out/(name+".json")).write_bytes(payload)
    print(name,len(data),hashlib.sha256(payload).hexdigest())
