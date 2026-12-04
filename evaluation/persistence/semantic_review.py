"""Build blind, source-paired review items from a chronological grounding replay."""

import argparse
import json
from pathlib import Path

from text_to_graph.store import key

CREATIONS = {
    "grounded introduction",
    "new grounded name",
    "distinct grounded introduction",
    "new scoped identifier",
}


def packet(documents, result, arm):
    items, mapping = {}, []
    for doc in documents:
        data = result["streams"][doc["doc"]]["arms"][arm]
        prior = []
        for i, evidence in enumerate(data["evidence"]):
            links = {tuple(l["span"]): l for l in data["links"] if l["sentence"] == i}
            spans = sorted(
                (m for m in evidence["spans"] if not m["primary"]),
                key=lambda m: (m["end"], m["start"]),
            )
            for m in spans:
                a, b = m["start"], m["end"]
                loc = [i, a, b]
                mid = key(evidence["delta"], a, b)
                earlier = [(p, e) for p, e in prior if p[0] < i or p[2] <= a]
                eid = key("entity", mid) if m["reason"] in CREATIONS else None
                if (a, b) in links:
                    link = links[a, b]
                    eid = link["entity"]
                    witnesses = link.get(
                        "witnesses", [p for p, e in earlier if e == eid]
                    )
                    if not witnesses:
                        raise ValueError(f"Missing evidence for {doc['doc']} {loc}")
                    item = {
                        "text": [s["text"] for s in doc["sentences"][: i + 1]],
                        "target": loc,
                        "prior_mentions_of_proposed_entity": witnesses,
                        "other_earlier_mentions": [
                            p for p, _ in earlier if p not in witnesses
                        ],
                    }
                    uid = key(item)[:20]
                    items[uid] = item
                    mapping.append(
                        {
                            "item": uid,
                            "doc": doc["doc"],
                            "sentence": i,
                            "span": [a, b],
                            "head": m["head"] or [a, b],
                            "origin": witnesses[0],
                            "exact_correct": link["correct"]
                            if "mentions" in doc["sentences"][i]
                            else None,
                        }
                    )
                prior.append((loc, eid))
    return items, mapping


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument(
        "--input", action="append", nargs=2, metavar=("SPLIT", "RESULT"), required=True
    )
    p.add_argument("--arm", default="4")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    splits = json.loads(args.manifest.read_text())["splits"]
    items, index = {}, []
    for split, path in args.input:
        batch, rows = packet(
            splits[split], json.loads(Path(path).read_text()), args.arm
        )
        items.update(batch)
        index.extend(dict(split=split, **r) for r in rows)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "items.json").write_text(
        json.dumps(dict(sorted(items.items())), indent=2, ensure_ascii=False)
    )
    (args.out / "index.json").write_text(json.dumps(index, indent=2))
