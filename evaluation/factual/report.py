"""Paired factual answers and uncertainty by independent document group."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta

TREEBANK_DOCS = {
    "GUM_textbook_chemistry",
    "GUM_interview_libertarian",
    "GUM_news_sensitive",
    "Bulgaria accession",
    "DDT test-1",
    "Yasser Arafat question",
    "GUM_fiction_teeth",
    "Barcelona sports",
}


def exact(success, trials):
    if not trials:
        return None
    return [
        0
        if not success
        else round(float(beta.ppf(0.025, success, trials - success + 1)), 4),
        1
        if success == trials
        else round(float(beta.ppf(0.975, success + 1, trials - success)), 4),
    ]


def metrics(rows):
    counts = Counter(o for _, o in rows)
    correct, wrong = counts["correct"], counts["wrong"]
    answered = correct + wrong
    docs = defaultdict(list)
    for doc, outcome in rows:
        if outcome in {"correct", "wrong"}:
            docs[doc].append(outcome)
    # Resample entire document families so translations and paraphrases stay paired.
    clusters = defaultdict(Counter)
    for doc, outcome in rows:
        clusters[doc][outcome] += 1
    table = np.array(
        [[counts["correct"], counts["wrong"]] for counts in clusters.values()]
    )
    rng = np.random.default_rng(57389)
    samples = table[rng.integers(len(table), size=(5000, len(table)))].sum(axis=1)
    totals = samples.sum(axis=1)
    supported = totals > 0
    interval = (
        np.quantile(samples[supported, 0] / totals[supported], [0.025, 0.975])
        .round(4)
        .tolist()
        if supported.any()
        else None
    )
    clean = sum(all(o == "correct" for o in outcomes) for outcomes in docs.values())
    return {
        "queries": len(rows),
        "answered": answered,
        "correct": correct,
        "wrong": wrong,
        "abstain": counts["abstain"],
        "correct_withhold": counts["correct_withhold"],
        "precision": round(correct / answered, 4) if answered else None,
        "coverage": round(answered / len(rows), 4),
        "precision_95ci_document_bootstrap": interval,
        "answered_documents": len(docs),
        "fully_correct_answered_documents": clean,
        "fully_correct_document_rate_95ci": exact(clean, len(docs)),
    }


def score(data):
    groups = defaultdict(list)
    for row in data:
        for _, family, _, _, outcome in row["results"]:
            keys = ["overall", "language/" + row["lang"], "family/" + family]
            if row["split"] == "blind":
                keys.append(
                    "source/treebank"
                    if row["doc"] in TREEBANK_DOCS
                    else "source/authored"
                )
            for key in keys:
                groups[row["split"], key].append((row["doc"], outcome))
    report = defaultdict(dict)
    for (split, key), rows in groups.items():
        report[split][key] = metrics(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    arms = [
        [json.loads(line) for line in path.read_text().splitlines()]
        for path in (args.baseline, args.candidate)
    ]

    def questions(arm):
        return [
            (r["doc"], r["split"], r["lang"], q[:3]) for r in arm for q in r["results"]
        ]

    assert questions(arms[0]) == questions(arms[1])
    print(
        json.dumps(
            {
                label: score(arm)
                for label, arm in zip(("baseline", "candidate"), arms, strict=True)
            },
            indent=2,
        )
    )
