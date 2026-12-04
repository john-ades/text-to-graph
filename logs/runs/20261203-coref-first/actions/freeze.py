"""Freeze model inputs and evaluation-only spans before any new predictions."""
import hashlib
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "evaluation/persistence")
from grounding_corpus import gum_sentence

out = Path("build/coref-first")
inputs = json.loads(Path("build/grounding-v4/manifest.json").read_text())["inputs"]
docs = {}
for filename, expected in inputs.items():
    raw = Path(filename).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected
    for doc in re.split(r"(?=^# newdoc id = )", raw.decode(), flags=re.M):
        if not doc.startswith("# newdoc id = "):
            continue
        name = doc.splitlines()[0].split()[-1]
        origin = re.search(r"^# meta::sourceURL = (.+)$", doc, re.M)
        blocks = [b for b in doc.split("\n\n") if re.search(r"^# text = ", b, re.M)]
        docs[name] = (origin[1] if origin else name, blocks)

# Exact person-name strings, manually read from the first two corpus sentences.
# All biographies whose heading names the person and whose next segment opens
# with their name are included. Periods, commas and honors stay in the input.
bio_leads = {
    "emperor": "Joshua Abraham Norton", "dvorak": "Antonín Leopold Dvořák",
    "jespersen": "Jens Otto Harry Jespersen", "bernoulli": "Daniel Bernoulli",
    "enfant": "Pierre Charles L'Enfant", "fillmore": "Charles J. Fillmore",
    "goode": "Matthew William Goode", "hadid": "Dame Zaha Mohammad Hadid",
    "higuchi": "Ichiyō Higuchi", "jerome": "Jerome", "marbles": "Jenna Nicole Mourey",
    "moreau": "Jeanne Moreau", "nida": "Eugene A. Nida",
    "padalecki": "Jared Tristan Padalecki", "theodorus": "Theodorus of Tabennese",
}
cases = []

def add(key, group, parts, left, right, same, source=None):
    offset = len(" ".join(parts[:-1])) + 1
    a, b = parts[0].index(left), parts[-1].index(right)
    pair = {"a": [a, a+len(left)], "b": [offset+b, offset+b+len(right)], "same": same}
    cases.append(dict(id=key, group=group, parts=parts, pairs=[pair], source=source))

for key, lead in bio_leads.items():
    source, blocks = docs["GUM_bio_" + key]
    parts = [re.search(r"^# text = (.+)$", b, re.M)[1] for b in blocks[:2]]
    assert parts[1].startswith(lead)
    add("bio-" + key, "focal" if key == "dvorak" else "biography",
        parts, parts[0].rstrip(","), lead, True, source)

# Controls identify two different people explicitly; release labels never enter model input.
negatives = [
    ("Ana Torres", "Her daughter, Ana Isabel Torres, served as the town clerk.", "Ana Isabel Torres"),
    ("Daniel Bell", "His father, Daniel James Bell, ran the family business.", "Daniel James Bell"),
    ("Ravi Rao", "The subject's younger brother, Ravi Kumar Rao, became a teacher.", "Ravi Kumar Rao"),
    ("Anna Keller", "Another woman, Anna Maria Keller, was mistakenly credited with the discovery.", "Anna Maria Keller"),
    ("Evan Morgan", "His namesake Evan Thomas Morgan lived a century earlier.", "Evan Thomas Morgan"),
    ("Julia Márquez", "Her grandmother Julia Elena Márquez taught her to read.", "Julia Elena Márquez"),
    ("Samuel Reed signed the register.", "His son, also named Samuel Reed, signed on the next line.", "Samuel Reed"),
    ("Maya Chen was a doctor.", "A different Maya Chen coached the school team.", "Maya Chen"),
    ("Nora Blake interviewed the applicant.", "The applicant was another Nora Blake with the same name.", "Nora Blake"),
    ("Omar Aziz arrived at the reunion.", "A second Omar Aziz introduced himself to the first.", "Omar Aziz"),
    ("Lena Ortiz played the violin.", "Her cousin Lena Ortiz played the piano alongside her.", "Lena Ortiz"),
    ("David Park joined the council.", "His late grandfather, also called David Park, had held that seat before him.", "David Park"),
]
for i,(first, second, other) in enumerate(negatives):
    left = first if i < 6 else other
    add(f"namesakes-{i+1:02d}", "namesake", [first, second], left, other, False)

# A separate chronological check of the first later surname. Never add its text to the focal case.
source, blocks = docs["GUM_bio_dvorak"]
parts = [re.search(r"^# text = (.+)$", block, re.M)[1] for block in blocks[:4]]
add("dvorak-later", "later", parts, "Antonín Dvořák", "Dvořák", True, source)

# One representative adjacent-sentence window per source, in at most three
# sources per genre, from sources outside every previous graph evaluation here.
used = {v["source"] for v in cases if v["source"]}
for manifest in ["build/grounding-v4/manifest.json","build/identity-v5/fresh-manifest.json"]:
    for split in json.loads(Path(manifest).read_text())["splits"].values():
        used.update(row["source"] for row in split)
for f in [*Path("build/v5-alternatives").glob("pair-*/cohort.json"),
          *[Path("build/identity-v5") / g / "cohort.json" for g in ("shared","validation-stream")]]:
    used.update(row["source"] for row in json.loads(f.read_text()))
def rank(key):
    return hashlib.sha256(("coref-first/1/" + key).encode()).hexdigest()
genres = defaultdict(list)
for name,(source,blocks) in docs.items():
    if source in used:
        continue
    sentences = [gum_sentence(b) for b in blocks]
    windows = []
    for i,(a,b) in enumerate(itertools.pairwise(sentences)):
        if not a or not b or not 6 <= len((a["text"]+" "+b["text"]).split()) <= 70:
            continue
        offset = len(a["text"]) + 1
        pairs = {}
        for u,v in itertools.product(a["annotations"],b["annotations"]):
            if u["type"] != "person" or v["type"] != "person":
                continue
            first = tuple(u["span"])
            other = tuple(offset+x for x in v["span"])
            key = (first,other)
            same = u["chain"] == v["chain"]
            if key in pairs and pairs[key]["same"] != same:
                raise ValueError((name,i,key))
            pairs[key] = dict(a=first,b=other,same=same)
        if not any(x["same"] for x in pairs.values()):
            continue
        windows.append((rank(f"{name}/{i}"), dict(id=f"gum-{name}-{i}", group="general",
                source=source, genre=name.split("_")[1], sentence=i,
                parts=[a["text"],b["text"]],pairs=list(pairs.values()))))
    if windows:
        genres[name.split("_")[1]].append((rank(name),min(windows, key=lambda x:x[0])[1]))
for genre, choices in sorted(genres.items()):
    count = 0
    for _,row in sorted(choices, key=lambda x:x[0]):
        if row["source"] not in used:
            cases.append(row)
            used.add(row["source"])
            count += 1
            if count == 3:
                break
assert len({row["id"] for row in cases}) == len(cases)
for row in cases:
    text = " ".join(row["parts"])
    for pair in row["pairs"]:
        a,b = pair["a"]; c,d = pair["b"]
        assert 0 <= a < b <= c < d <= len(text)
for file, data in [("cases",cases),("inputs",[{k:c[k] for k in ("id","parts")} for c in cases])]:
    payload = (json.dumps(data, ensure_ascii=False,indent=2)+"\n").encode()
    (out/(file+".json")).write_bytes(payload)
    print(file,len(cases),hashlib.sha256(payload).hexdigest())
print({g:sum(c["group"]==g for c in cases) for g in {c["group"] for c in cases}})
one = next(c for c in cases if c["id"] == "bio-dvorak")
(out/"confirm").mkdir(exist_ok=True)
(out/"confirm/inputs.json").write_text(json.dumps([{k:one[k] for k in ("id","parts")}],ensure_ascii=False,indent=2)+"\n")
