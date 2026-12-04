"""Count supported links and locate paired changes on the complete mixed-source replay."""
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0, "evaluation/persistence")
from semantic_scorecard import decisions

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/identity-v5/shared")
directory = root / "review"
def read(path):
    return json.loads(path.read_text())
items, index, a, b = [read(directory / (k + ".json")) for k in ("items", "index", "a", "b")]
adjudication = directory / "adjudicated.json"
labels = decisions(items, a, b, read(adjudication) if adjudication.exists() else None)
agree = sum(a[k]["verdict"] == b[k]["verdict"] for k in items)
output = {"items": len(items), "agreement": agree, "arms": {}, "yield": {}}
supported = {}
for name, links in index.items():
    counts = Counter(labels[r["item"]] for r in links)
    source_scope = Counter()
    examples = []
    supported[name] = set()
    for r in links:
        item = items[r["item"]]
        i, start, end = item["target"]
        source = item["text"][i]["source"]
        prior = {item["text"][t]["source"] for t, _, _ in item["prior_mentions_of_proposed_entity"]}
        scope = "cross-source only" if source not in prior else "within or returning source"
        verdict = labels[r["item"]]
        source_scope[(scope, verdict)] += 1
        key = (source, r["sentence"], item["text"][i]["text"][start:end], start, end)
        if verdict == "same":
            supported[name].add(key)
        else:
            examples.append({"target": key, "verdict": verdict, "item": r["item"], "reviewer_a": a[r["item"]], "reviewer_b": b[r["item"]]})
    output["arms"][name] = {"accepted": len(links), "supported": counts["same"], "precision": counts["same"]/len(links) if links else None,
                             "verdicts": dict(counts), "scope": {"/".join(k): v for k, v in source_scope.items()}, "errors": examples}
for arm in supported.keys() - {"4"}:
    output["yield"][arm] = {"lost":sorted(supported["4"]-supported[arm]), "gained":sorted(supported[arm]-supported["4"])}
(directory / "scorecard.json").write_text(json.dumps(output, indent=2))
print("Agreement", agree, "/", len(labels))
for arm, r in output["arms"].items():
    print(arm, r["verdicts"],r["scope"])
print(output["yield"])
