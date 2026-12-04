"""Explicit speaker and direction boundaries in original document coordinates."""

import re
from bisect import bisect_left, bisect_right

MARK = re.compile(
    r"(?m)^[ \t]*(?:(?P<label>[^\W\d_][\w’' -]{0,48}?)(?::[ \t]*|[ \t]*(?=\r?$))"
    r"|(?P<direction>(?i:enter|exit|exeunt)\b[^\n]*))|(?P<bracket>\[[^\]\n]+\])"
)
SECTION = re.compile(
    r"(?i)^(act|scene|chapter|part|section|appendix|table|figure|note|warning)\b"
)


def passages(text):
    start, speaker = 0, None
    marks = list(MARK.finditer(text))
    standalones = {
        m["label"].strip()
        for m in marks
        if m["label"]
        and not m[0].rstrip().endswith(":")
        and not SECTION.match(m["label"])
        and (m["label"].isupper() or m["label"].istitle())
    }
    has_turns = len(standalones) >= 2 or any(
        m["label"]
        and m[0].rstrip().endswith(":")
        and not SECTION.match(m["label"])
        and (m["label"].isupper() or m["label"].istitle())
        for m in marks
    )
    for mark in marks:
        if (
            mark["direction"]
            and not has_turns
            and not re.match(r"(?i:exeunt\b|exit\s*,)|Enter\s+[A-Z]", mark["direction"])
        ):
            continue
        label = mark["label"]
        if label:
            label = label.strip()
            colon = mark[0].rstrip().endswith(":")
            heading = SECTION.match(label)
            if heading and not has_turns:
                continue
            if (
                not colon
                and not heading
                and not label.lower().split()[0] in {"enter", "exit", "exeunt"}
                and len(standalones) < 2
            ):
                continue
            if not heading and not (
                len(label.split()) <= 4
                and (
                    label.isupper()
                    or (colon and label.istitle())
                    or all(w.istitle() for w in label.split())
                    and len(label.split()) > 1
                )
            ):
                continue
            if not colon and label.lower().split()[0] in {"enter", "exit", "exeunt"}:
                label = None
        if (
            not label
            and mark["bracket"]
            and not speaker
            and not re.match(r"(?i)\[(enter|exit|exeunt)\b", mark[0])
        ):
            continue
        if start < mark.start():
            yield start, mark.start(), speaker, False
        if label:
            speaker = (
                None
                if heading
                else (mark.start("label"), mark.start("label") + len(label))
            )
        else:
            yield mark.start(), mark.end(), None, True
        start = mark.end()
    if start < len(text):
        yield start, len(text), speaker, False


def split_routes(text, routes):
    pieces = list(passages(text))
    ends = [end for _, end, _, _ in pieces]
    for left, right, reading in routes:
        for i in range(bisect_right(ends, left), len(pieces)):
            start, end, speaker, direction = pieces[i]
            if start >= right:
                break
            yield max(left, start), min(right, end), reading, speaker, direction


def attribute(builder):
    from .quotation import boundaries, sync_projections

    quotes = boundaries(builder.text)
    routes = builder.graph.profile["routes"]
    ends = [r["end"] for r in routes]
    for event in builder.graph.nodes:
        if event["kind"] != "event":
            continue
        span = builder.spans[event["evidence"][0]]
        i = bisect_right(ends, span["start"])
        if i == len(routes) or routes[i]["start"] > span["start"]:
            continue
        route = routes[i]
        scope = event["scope"]
        if route.get("stage_direction"):
            scope["source_kind"] = "stage_direction"
        if (speaker := route.get("turn_speaker")) and not any(
            a <= span["start"] < z for a, z in quotes
        ):
            scope.setdefault("attributed_to", speaker)
            scope["source_kind"] = "turn"
    # Follow the original modifier's dependency path to its clause. A property
    # described in a question or quotation inherits that event's qualifications.
    tokens = {t["id"]: t for t in builder.graph.tokens}
    by_span = {t["evidence"]: t for t in tokens.values()}
    events = {n["evidence"][0]: n for n in builder.graph.nodes if n["kind"] == "event"}
    for edge in builder.graph.edges:
        if edge["predicate"] != "HAS_PROPERTY" or edge.get("source_event"):
            continue
        token = by_span.get(edge["evidence"][-1])
        seen = set()
        while token and token["id"] not in seen:
            seen.add(token["id"])
            if owner := events.get(token["evidence"]):
                if owner["scope"] != {"polarity": "positive", "modality": "asserted"}:
                    edge["source_event"] = owner["id"]
                break
            token = tokens.get(token.get("head"))
    speakers = {
        n["id"]: n["scope"].get("attributed_to")
        for n in events.values()
        if n["scope"].get("source_kind") == "turn"
    }
    possessives = {"my", "mi", "mis", "mein", "meine", "meinen", "mon", "ma", "mes"}
    possessive_spans = sorted(
        (
            builder.spans[t["evidence"]]
            for t in tokens.values()
            if t["dependency"] in {"poss", "det:poss", "nmod:poss", "det"}
            and builder.spans[t["evidence"]]["text"].casefold() in possessives
        ),
        key=lambda span: span["start"],
    )
    starts = [span["start"] for span in possessive_spans]
    for edge in list(builder.graph.edges):
        speaker = speakers.get(edge["source"])
        if (
            not speaker
            or builder.nodes[edge["target"]]["kind"] not in {"entity", "value"}
            or len(edge.get("evidence", [])) < 2
        ):
            continue
        support = builder.spans[edge["evidence"][-1]]
        phrase = support["text"].casefold()
        if phrase in {
            "i",
            "me",
            "yo",
            "mí",
            "ich",
            "mich",
            "mir",
            "je",
            "moi",
        } and edge["predicate"] not in {"CONTENT", "CONDITION"}:
            edge["target"] = speaker
        else:
            # The possessive determiner belongs to the participant phrase.
            left = bisect_left(starts, support["start"])
            right = bisect_left(starts, support["end"])
            for cue in possessive_spans[left:right]:
                noun = tokens.get(by_span[cue["id"]].get("head"))
                if not noun:
                    continue
                nominal = builder.spans[noun["evidence"]]
                parent = tokens.get(noun.get("head"))
                if (
                    parent
                    and support["start"]
                    <= builder.spans[parent["evidence"]]["start"]
                    < support["end"]
                ):
                    continue
                if (
                    support["start"]
                    <= nominal["start"]
                    < nominal["end"]
                    <= support["end"]
                ):
                    builder.edge(
                        edge["target"],
                        "POSSESSOR",
                        speaker,
                        [support["id"], cue["id"]],
                        source_event=edge["source"],
                    )
    sync_projections(builder)
