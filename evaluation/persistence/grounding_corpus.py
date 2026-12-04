"""Freeze source-disjoint two-sentence mention/coreference streams from LitBank and GUM."""

import argparse
import itertools
import json
import re
from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).parent
GENRES = {
    "conversation": "dialogue",
    "interview": "dialogue",
    "podcast": "dialogue",
    "news": "factual",
    "bio": "factual",
    "voyage": "factual",
    "academic": "technical",
    "textbook": "technical",
    "whow": "technical",
}
STRATA = ("literary", "dialogue", "factual", "technical")


def digest(text):
    return sha256(text.encode()).hexdigest()


def window(doc, source, genre, sentences):
    possible = []
    for i, (a, b) in enumerate(itertools.pairwise(sentences)):
        if (
            not a
            or not b
            or not (4 <= len((a["text"] + " " + b["text"]).split()) <= 50)
        ):
            continue
        if not {m[2] for m in a["mentions"]} & {m[2] for m in b["mentions"]}:
            continue
        possible.append((digest(f"v4-window/{doc}/{i}"), i, [a, b]))
    if possible:
        _, i, pair = min(possible)
        return {
            "doc": doc,
            "source": source,
            "genre": genre,
            "first_sentence": i,
            "sentences": pair,
        }


def litbank(root):
    seen = {
        x["work"]
        for x in json.loads((HERE / "revision-prose.json").read_text())["passages"]
    }
    for ann in sorted(root.glob("*.ann")):
        if ann.stem in seen:
            continue
        raw = ann.with_suffix(".txt").read_text()
        lines = raw.splitlines(keepends=True)
        starts, off = [], 0
        for line in lines:
            starts.append(off)
            off += len(line)
        sentences = [{"text": line.rstrip("\r\n"), "mentions": []} for line in lines]
        for rec in ann.read_text().splitlines():
            if not rec.startswith("T"):
                continue
            fields = rec.split("\t", 2)
            if len(fields) != 3:
                continue
            spec = fields[1].split()
            if len(spec) != 3 or not re.search(r"-\d+$", spec[0]):
                continue
            a, b = map(int, spec[1:])
            assert raw[a:b] == fields[2]
            i = bisect_right(starts, a) - 1
            if b <= starts[i] + len(sentences[i]["text"]):
                sentences[i]["mentions"].append([a - starts[i], b - starts[i], spec[0]])
        yield window(ann.stem, ann.stem, "literary", sentences)


def gum_sentence(block):
    text = re.search(r"^# text = (.+)$", block, re.MULTILINE)
    if not text:
        return None
    text = text[1]
    cursor = 0
    active = defaultdict(list)
    mentions = []
    annotations = []
    for row in block.splitlines():
        f = row.split("\t")
        if len(f) != 10 or not f[0].isdigit():
            continue
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(f[1], cursor):
            return None  # Nonliteral UD expansion. Exclude the complete window.
        end = cursor + len(f[1])
        entity = re.search(r"(?:^|\|)Entity=([^|]+)", f[9])
        if entity:
            value = entity[1]
            # Opening brackets include entity features. A close on a later token
            # specifies its chain explicitly, e.g. "12)8)".
            pattern = r"\((\d+)-[^()]*?(?=\(|\)|$)(\)?)|(\d+)\)"
            pos = 0
            for match in re.finditer(pattern, value):
                if match.start() != pos:
                    return None
                pos = match.end()
                cid = match[1] or match[3]
                if match[1]:
                    features = match[0].strip("()").split("-", 6)
                    active[cid].append((cursor, features))
                if match[2] or match[3]:
                    if not active[cid]:
                        return None
                    start, features = active[cid].pop()
                    mentions.append([start, end, cid])
                    annotations.append(
                        {
                            "span": [start, end],
                            "chain": cid,
                            "type": features[1],
                            "minspan": features[4] if len(features) > 4 else None,
                            "identity": features[6] if len(features) > 6 and features[6] not in {"","_"} else None,
                        }
                    )
            if pos != len(value):
                return None
        cursor = end
    if any(active.values()) or text[cursor:].strip():
        return None
    return {"text": text, "mentions": mentions, "annotations": annotations}


def gum(paths):
    for path in paths:
        for doc in re.split(
            r"(?=^# newdoc id = )", path.read_text(), flags=re.MULTILINE
        ):
            if not doc.startswith("# newdoc id"):
                continue
            name = doc.splitlines()[0].split(" = ")[1]
            genre = GENRES.get(name.split("_")[1])
            if not genre:
                continue
            src = re.search(r"^# meta::sourceURL = (.+)$", doc, re.MULTILINE)
            yield window(
                name,
                src[1] if src else name,
                genre,
                [gum_sentence(block) for block in doc.strip().split("\n\n")],
            )


def freeze(lit, conllu, target):
    pool = defaultdict(list)
    seen = set()
    docs = [doc for doc in [*litbank(lit), *gum(conllu)] if doc]
    for doc in sorted(docs, key=lambda d: digest("v4-source/" + d["doc"])):
        if doc["source"] not in seen:
            seen.add(doc["source"])
            pool[doc["genre"]].append(doc)
    result = {"dev": [], "locked": []}
    for genre, n in zip(STRATA, (8, 8, 7, 7)):
        assert len(pool[genre]) >= 25 + n, (genre, len(pool[genre]))
        result["dev"] += pool[genre][:n]
        result["locked"] += pool[genre][n : n + 25]
    manifest = {
        "splits": result,
        "inputs": {str(p): sha256(p.read_bytes()).hexdigest() for p in conllu},
        "litbank_rev": "3e50db0ffc033d7ccbb94f4d88f6b99210328ed8",
        "release": {
            "dev_recall_gain": 0.10,
            "dev_max_precision_drop": 0.02,
            "locked_per_genre": 25,
            "minimum_pooled_precision": 0.99,
            "minimum_lower_bound": 0.99,
            "independent_acceptances_per_source": 1,
            "precision_looks": [400, 800, 1600, 3200],
            "alpha_per_look": [0.025, 0.0125, 0.00625, 0.00625],
        },
    }
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--litbank", type=Path, required=True)
    p.add_argument("--gum", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    freeze(args.litbank, args.gum, args.output)
