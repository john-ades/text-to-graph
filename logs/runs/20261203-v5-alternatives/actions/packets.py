"""Assemble blind work from the union of policies, retaining exact historical judgments."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "evaluation/persistence")
from semantic_stream_review import shared_packet
from semantic_review import packet

base = Path("build/identity-v5")
root = Path("build/v5-alternatives")
p = argparse.ArgumentParser()
p.add_argument("group")
p.add_argument("--version-dir", default="dev")
args = p.parse_args()
group = args.group
dst = root / "review" / group
dst.mkdir(parents=True, exist_ok=True)

def read(path):
    return json.loads(path.read_text())

def write(name, value):
    (dst / (name + ".json")).write_text(json.dumps(value, ensure_ascii=False))

if group in {"dev", "locked", "fresh"}:
    manifest = base / "fresh-manifest.json" if group == "fresh" else Path("build/grounding-v4/manifest.json")
    docs = read(manifest)["splits"][group]
    raw = read(root / "windows" / (group + ".json"))
    items, idx = packet(docs, raw, "alternatives")
    prev = read(base / "final-review/index.json")
    index = {"alternatives": idx}
    for arm in ("4", "5"):
        index[arm] = prev[f"{group}/{arm}"]
    for rows in index.values():
        old_items = read(base / "final-review/items.json")
        items.update({r["item"]: old_items[r["item"]] for r in rows if r["item"] in old_items})
else:
    fresh = group.startswith("pair-")
    data = root / group if fresh else base / group
    docs = read(data / "cohort.json")
    result = root / (("fresh" if fresh else args.version_dir)) / group
    oldfiles = {arm: (result / (arm + ".json") if fresh else data / ("v" + arm + ".json")) for arm in ("4","5")}
    paths = {**oldfiles, **{arm: result / (arm + ".json") for arm in ("local","alternatives")}}
    arms = {name: read(file)["observations"] for name, file in paths.items()}
    items, index = shared_packet(docs, arms)
write("items", items)
write("index", index)
votes = [{}, {}]
for i, reviewer in enumerate(("a","b")):
    for earlier in (base/"review",base/"final-review",base/"shared/review",base/"validation-stream/review",root/"review"/"iteration-shared",root/"review"/"iteration-validation",root/"iteration-three"/"review"/group,dst):
        for stem in ("prior-"+reviewer,reviewer):
            file = earlier / (stem + ".json")
            if file.exists():
                votes[i].update(read(file))
    write("prior-" + reviewer, {k:v for k,v in votes[i].items() if k in items})
new = {k:items[k] for k in sorted(items) if not all(k in vote for vote in votes)}
write("new",new)
print(group, "accepted by arm", {a:len(rows) for a,rows in index.items()}, "unique new judgments",len(new),flush=True)
