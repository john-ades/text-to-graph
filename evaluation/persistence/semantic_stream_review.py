"""Build blind identity packets for interleaved whole-document graph replays."""

import argparse
import json
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path


def shared_packet(documents, arms):
    timeline = [
        (doc["doc"], i, sent["text"])
        for i, aligned in enumerate(zip_longest(*(d["sentences"] for d in documents)))
        for doc, sent in zip(documents, aligned)
        if sent is not None
    ]
    positions = {(doc, sentence): n for n, (doc, sentence, _) in enumerate(timeline)}
    items, indexes = {}, {}
    for arm, observations in arms.items():
        earlier = []
        indexes[arm] = []
        for obs in observations:
            if obs["primary"]:
                continue
            order = positions[obs["doc"], obs["sentence"]]
            a, b = obs["span"]
            decision = obs["decisions"][0]
            target = [order, a, b]
            if decision["action"] == "link":
                witnesses, alternatives = [], []
                for location, history in earlier:
                    if location[0] == order and location[2] > a:
                        continue
                    as_of = [
                        d
                        for d in history
                        if d["commit_order"] < decision["commit_order"]
                        or (location[0] == order and d["revision"] == 0)
                    ]
                    if not as_of:
                        continue
                    entity = as_of[-1].get("entity")
                    if entity == decision["entity"]:
                        witnesses.append(location)
                    elif entity in decision["candidates"] or order - location[0] <= 2:
                        alternatives.append(location)
                if not witnesses:
                    raise ValueError(
                        f"Accepted identity has no earlier witness in {arm} at {target}"
                    )
                item = {
                    "text": [
                        {"source": doc, "text": text}
                        for doc, _, text in timeline[: order + 1]
                    ],
                    "target": target,
                    "prior_mentions_of_proposed_entity": witnesses,
                    "other_earlier_mentions": alternatives,
                }
                uid = sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()[:20]
                items[uid] = item
                indexes[arm].append(
                    {
                        "item": uid,
                        "doc": obs["doc"],
                        "sentence": obs["sentence"],
                        "span": [a, b],
                    }
                )
            earlier.append((target, obs["decisions"]))
    return items, indexes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument(
        "--arm", nargs=2, action="append", metavar=("NAME", "REPLAY"), required=True
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if len(dict(args.arm)) != len(args.arm):
        p.error("Duplicate arm names")
    docs = json.loads(args.cohort.read_text())
    arms = {
        name: json.loads(Path(f).read_text())["observations"] for name, f in args.arm
    }
    items, index = shared_packet(docs, arms)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "items.json").write_text(
        json.dumps(dict(sorted(items.items())), ensure_ascii=False)
    )
    (args.out / "index.json").write_text(json.dumps(index, indent=2))
    print(len(items), {k: len(v) for k, v in index.items()})
