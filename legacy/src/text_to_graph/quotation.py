"""Resolve complete quotation spans using source offsets and grounded speech events."""

import re
from collections import defaultdict

from .clause_rules import SPEECH, qualify_content

MARKS = re.compile(r"`\x60|''|[«»“”„‘’「」『』\"]")
PAIRS = {
    "«": "»",
    "“": "”",
    "„": "“",
    "‘": "’",
    "「": "」",
    "『": "』",
    "`\x60": "''",
    '"': '"',
}


def boundaries(text):
    stack, pairs = [], []
    for match in MARKS.finditer(text):
        mark = match[0]
        if (
            mark == "’"
            and match.start()
            and text[match.start() - 1 : match.start()].isalnum()
            and text[match.end() : match.end() + 1].isalnum()
        ):
            continue
        if stack and PAIRS[stack[-1][0]] == mark:
            _, start = stack.pop()
            pairs.append((start, match.start()))
        elif mark in PAIRS:
            stack.append((mark, match.end()))
    return pairs


def resolve_quotes(b):
    regions = boundaries(b.text)
    if not regions:
        sync_projections(b)
        return
    events = {
        n["id"]: b.spans[n["evidence"][0]]
        for n in b.graph.nodes
        if n["kind"] == "event"
    }
    speech = {e for e in events if b.nodes[e]["canonical_id"] in SPEECH}
    speakers, contents = defaultdict(set), defaultdict(set)
    for edge in b.graph.edges:
        if edge["source"] in speech:
            if edge["predicate"] == "SPEAKER":
                speakers[edge["source"]].add(edge["target"])
            elif edge["predicate"] == "CONTENT":
                contents[edge["source"]].add(edge["target"])
    # Smallest containing quote owns a predicate. Resolve outer reports first.
    owner = {
        e: min(
            (r for r in regions if r[0] <= s["start"] < r[1]),
            key=lambda r: r[1] - r[0],
            default=None,
        )
        for e, s in events.items()
    }
    invalid_links = set()
    for event, region in owner.items():
        scope = b.nodes[event]["scope"]
        report = scope.get("reported_by")
        report_region = owner.get(report)
        if report_region and not (
            report_region[0] <= events[event]["start"] < report_region[1]
        ):
            # A reporting predicate inside a closed quotation cannot govern
            # narration outside that quotation.
            scope.pop("reported_by", None)
            scope.pop("attributed_to", None)
            scope["modality"] = "unknown"
            invalid_links.add((report, event))
    for region in sorted(regions, key=lambda r: r[0]):
        start, end = region
        inside = {e for e in events if owner[e] == region}
        candidates = set()
        for parent in speech - inside:
            anchor = events[parent]
            if start <= anchor["start"] < end:
                continue
            gap = (
                b.text[anchor["end"] : start]
                if anchor["end"] <= start
                else b.text[end : anchor["start"]]
            )
            if (
                len(gap) <= 16
                and not re.search(r"[\w.!?\n]", gap)
                or contents[parent] & inside
                and not re.search(r"[.!?]\s+\w", gap)
            ):
                candidates.add(parent)
        parent = next(iter(candidates)) if len(candidates) == 1 else None
        speaker = next(iter(speakers[parent])) if len(speakers[parent]) == 1 else None
        for event in sorted(inside, key=lambda e: (events[e]["start"], e)):
            scope = b.nodes[event]["scope"]
            if scope.get("reported_by") in inside:
                continue
            if scope.get("governed_by") in inside:
                if (
                    parent
                    and speaker
                    and b.nodes[parent]["scope"]["polarity"] == "positive"
                ):
                    scope.setdefault("reported_by", parent)
                    scope.setdefault("attributed_to", speaker)
                continue
            if parent:
                qualify_content(b, parent, event, speaker)
            elif len(candidates) > 1:
                previous = scope.pop("reported_by", None)
                scope.pop("attributed_to", None)
                scope["modality"] = "unknown"
                invalid_links.update((r, event) for r in candidates | {previous})
            elif not scope.get("reported_by"):
                scope["modality"] = "unknown"
    if invalid_links:
        b.graph.edges[:] = [
            e
            for e in b.graph.edges
            if e["predicate"] != "CONTENT"
            or (e["source"], e["target"]) not in invalid_links
        ]
    sync_projections(b)


def sync_projections(b):
    # WordNet and quotation resolution can refine the scope after role binding.
    edges = []
    for edge in b.graph.edges:
        origin = edge.get("source_event")
        if origin:
            scope = b.nodes[origin]["scope"]
            if scope["modality"] == "unknown":
                continue
            edge["scope"] = scope.copy()
        edges.append(edge)
    b.graph.edges[:] = edges
    b.edges = {
        (e["source"], e["predicate"], e["target"], e.get("source_event")) for e in edges
    }
