"""Freeze cross-document identity probes using source labels before consulting model output."""

import argparse
import itertools
import json
import re
import sys
from collections import defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path

PERSISTENCE = Path(__file__).resolve().parents[1] / "persistence"
sys.path.insert(0, str(PERSISTENCE))
from grounding_corpus import gum_sentence

INPUTS = [
    Path("build/specialists/train.conllu"),
    Path("build/factual/en_gum-ud-dev.conllu"),
    Path("build/factual/en_gum-ud-test.conllu"),
]
# These annotations refer to collectives or an office rather than a particular person.
COLLECTIVES = {
    "Indigenous_peoples_of_the_Americas",
    "Americans",
    "Jews",
    "President_of_the_United_States",
}


def span(text, term):
    start = text.index(term)
    return [start, start + len(term)]


def case_row(identity, text, term, source, **fields):
    return {
        "identity": identity,
        "text": text,
        "span": span(text, term),
        "surface": term,
        "source": source,
        **fields,
    }


def controlled():
    anchors, cases = [], []
    for s in json.loads((PERSISTENCE / "streams.json").read_text()):
        if s["split"] != "test":
            continue
        for key, field in (("a", "first"), ("b", "second")):
            identity = s["name"] + "-" + key
            anchors.append(
                case_row(identity, s[field], s["person"], "intro-" + identity)
            )
        for idx, (text, gold) in enumerate(s["probes"]):
            cases.append(
                case_row(
                    s["name"] + "-" + gold if gold else None,
                    text,
                    s["person"],
                    f"{s['name']}-probe-{idx}",
                    group="historical namesakes",
                )
            )
    extras = [
        (
            "john-sail",
            "John [staff:J1] restores wooden sailboats at the estuary.",
            "John",
        ),
        (
            "john-clock",
            "John [staff:J2] repairs antique clocks at the observatory.",
            "John",
        ),
        (
            "ship-marsh",
            "Oriole [fleet:M4] charts the brackish Kestrel estuary.",
            "Oriole",
        ),
        (
            "ship-glacier",
            "Oriole [fleet:G9] surveys the frozen glacier coast.",
            "Oriole",
        ),
    ]
    for identity, text, name in extras:
        anchors.append(case_row(identity, text, name, "intro-" + identity))
    probes = [
        ("john-sail", "John restored the wooden sailboats at the estuary.", "John"),
        ("john-clock", "John repaired the observatory's antique clocks.", "John"),
        (None, "John", "John"),
        (None, "A different person named John arrived.", "John"),
        (
            "ship-marsh",
            "The survey vessel that charted the brackish Kestrel estuary returned.",
            "The survey vessel",
        ),
        (
            "ship-glacier",
            "Oriole finished another survey along the frozen glacier coast.",
            "Oriole",
        ),
        ("ship-marsh", "Oriole [fleet:M4] returned to port.", "Oriole"),
        (None, "Oriole arrived.", "Oriole"),
    ]
    for idx, (identity, text, term) in enumerate(probes):
        cases.append(
            case_row(
                identity, text, term, f"extra-probe-{idx}", group="John and vessels"
            )
        )
    return anchors, cases


def wikified_mentions():
    found = defaultdict(list)
    for path in INPUTS:
        for doc in re.split(
            r"(?=^# newdoc id = )", path.read_text(), flags=re.MULTILINE
        ):
            if not doc.startswith("# newdoc"):
                continue
            name = doc.splitlines()[0].split(" = ")[-1]
            stamp = re.search(
                r"^# meta::dateCreated = (\d{4}-\d{2}-\d{2})$", doc, re.MULTILINE
            )
            origin = re.search(r"^# meta::sourceURL = (.+)$", doc, re.MULTILINE)
            if not stamp or not origin:
                continue
            for block in doc.split("\n\n"):
                sent = gum_sentence(block)
                if not sent or not 3 <= len(sent["text"].split()) <= 40:
                    continue
                text = sent["text"]
                proper = []
                cursor = 0
                for line in block.splitlines():
                    parts = line.split("\t")
                    if len(parts) == 10 and parts[0].isdigit():
                        start = text.index(parts[1], cursor)
                        cursor = start + len(parts[1])
                        if parts[3] == "PROPN":
                            proper.append((start, cursor))
                for a in sent["annotations"]:
                    identity = a["identity"]
                    lo, hi = a["span"]
                    surface = text[lo:hi]
                    if (
                        not identity
                        or identity in COLLECTIVES
                        or a["type"] not in {"person", "object", "animal"}
                        or not any(lo <= x < y <= hi for x, y in proper)
                        or len(surface.split()) > 6
                    ):
                        continue
                    found[identity].append(
                        {
                            "identity": identity,
                            "text": text,
                            "span": [lo, hi],
                            "surface": surface,
                            "source": name,
                            "url": origin[1],
                            "date": stamp[1],
                            "type": a["type"],
                        }
                    )
    return found


def normalized(text):
    return " ".join(re.findall(r"\w+", re.sub(r"['’]s\b", "", text.casefold())))


def natural():
    found = wikified_mentions()

    # A single calendar split prevents any memory source from postdating a probe.
    def options(year):
        res = {}
        for ident, rows in found.items():
            early = [r for r in rows if int(r["date"][:4]) <= year]
            late = [r for r in rows if int(r["date"][:4]) > year]
            pairs = [
                (a, b)
                for a, b in itertools.product(early, late)
                if a["source"] != b["source"]
                and a["url"] != b["url"]
                and a["text"] != b["text"]
            ]
            if pairs:
                res[ident] = pairs
        return res

    cut = max(range(1990, 2025), key=lambda year: (len(options(year)), -year))
    anchors, probes = [], []
    selected = options(cut)
    for ident, pairs in sorted(selected.items()):

        def priority(pair):
            a, b = pair
            changed = normalized(a["surface"]) != normalized(b["surface"])
            days = (date.fromisoformat(b["date"]) - date.fromisoformat(a["date"])).days
            return (
                -changed,
                -days,
                len(a["text"]) + len(b["text"]),
                a["source"],
                b["source"],
                a["text"],
                b["text"],
            )

        a, b = min(pairs, key=priority)
        anchors.append(dict(a, group="GUM"))
        probes.append(
            dict(
                b,
                group="GUM",
                anchor_surface=a["surface"],
                alias=normalized(a["surface"]) != normalized(b["surface"]),
                days=(
                    date.fromisoformat(b["date"]) - date.fromisoformat(a["date"])
                ).days,
            )
        )
    assert not {r["text"] for r in anchors} & {r["text"] for r in probes}
    assert not {r["source"] for r in anchors} & {r["source"] for r in probes}
    return anchors, probes, cut


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    anchors, cases = controlled()
    gum, queries, cutoff = natural()
    out = {
        "calendar_cutoff_dec_31": cutoff,
        "source_hashes": {str(p): sha256(p.read_bytes()).hexdigest() for p in INPUTS},
        "anchors": anchors + gum,
        "cases": cases + queries,
        "gaps": [0, 100, 1000],
        "k": 20,
    }
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(
        len(anchors),
        len(cases),
        len(gum),
        cutoff,
        [
            (r["identity"], r["anchor_surface"], r["surface"], r["days"])
            for r in queries
        ],
    )


if __name__ == "__main__":
    main()
