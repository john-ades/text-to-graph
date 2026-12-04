"""Evaluation-only attachment experiment over the extractor's saved syntax."""

from collections import defaultdict
from copy import deepcopy

FOCUS = {
    "en": {"also": "additive", "only": "exclusive"},
    "es": {"también": "additive", "solo": "exclusive"},
    "de": {"auch": "additive", "nur": "exclusive"},
}
QUANTIFIERS = {"each": "universal", "every": "universal", "some": "existential"}
CONNECTIVES = {
    "when": "WHEN",
    "because": "BECAUSE",
    "before": "BEFORE",
    "after": "AFTER",
}


def collect_evidence(view, evidence):
    referenced = set()

    def visit(value):
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key == "evidence":
                    referenced.update(item)
                else:
                    visit(item)

    for records in ("nodes", "edges", "unresolved"):
        visit(view[records])
    view["evidence"] = [s for s in evidence if s["id"] in referenced]
    return view


def candidate_view(record):
    view = deepcopy(record["grounded"])
    full = record["full"]
    nodes = {n["id"]: n for n in view["nodes"]}
    view["unresolved"].extend(
        deepcopy(r)
        for r in full["unresolved"]
        if r["kind"] == "routing_role" and r["source"] in nodes and r["target"] in nodes
    )
    if any(r["routing_status"] == "tentative" for r in full["profile"]["routes"]):
        return collect_evidence(view, full["evidence"])

    spans = {s["id"]: s for s in full["evidence"]}
    tokens = full["tokens"]
    by_id = {t["id"]: t for t in tokens}
    by_evidence = {t["evidence"]: t for t in tokens}
    children = defaultdict(list)
    for t in tokens:
        children[t["head"]].append(t)

    def contains(outer, inner):
        a, b = spans[outer], spans[inner]
        return a["start"] <= b["start"] and b["end"] <= a["end"]

    # Only attach to the unique external head of the supporting occurrence.
    # A compound label can be several tokens long. A co-occurring noun and
    # nominal-event hypothesis are different nodes even at the same offsets.
    nominal, events = defaultdict(set), defaultdict(set)
    for n in view["nodes"]:
        for span in n["evidence"] if n["kind"] == "entity" else n["evidence"][:1]:
            members = {t["id"] for t in tokens if contains(span, t["evidence"])}
            heads = [i for i in members if by_id[i]["head"] not in members]
            if len(heads) == 1:
                index = events if n["kind"] == "event" else nominal
                index[heads[0]].add(n["id"])

    def anchor(t):
        if not t:
            return None
        first, second = (
            (events, nominal) if t["pos"] in {"VERB", "AUX"} else (nominal, events)
        )
        matches = first.get(t["id"]) or second.get(t["id"], set())
        return next(iter(matches)) if len(matches) == 1 else None

    def lexical(t, kind, **fields):
        key = f"{kind}-{t['id']}"
        if key not in nodes:
            span = spans[t["evidence"]]
            nodes[key] = dict(
                id=key, kind=kind, label=span["text"], evidence=[span["id"]], **fields
            )
            view["nodes"].append(nodes[key])
        return key

    def link(a, role, b, support, **fields):
        edge = dict(source=a, predicate=role, target=b, evidence=support, **fields)
        if edge not in view["edges"]:
            view["edges"].append(edge)

    # The slot is grammatically filled even if its referent cannot be named.
    remaining = []
    for r in view["unresolved"]:
        t = by_evidence.get(r["evidence"][0]) if r.get("evidence") else None
        if (
            r["kind"] == "role"
            and t
            and t["pos"] == "PRON"
            and "PronType=Prs" in t["features"]
        ):
            target = lexical(t, "reference", reference_status="unresolved")
            link(
                r["event"],
                r["role"],
                target,
                [nodes[r["event"]]["evidence"][0], t["evidence"]],
            )
        else:
            remaining.append(r)
    view["unresolved"] = remaining

    for t in tokens:
        parent = by_id.get(t["head"])
        if not parent:
            continue
        head, child = anchor(parent), anchor(t)
        dep, word = t["dependency"], t["lemma"].casefold()
        lang = spans[t["evidence"]]["language"]
        support = [parent["evidence"], t["evidence"]]
        if lang != "en":
            continue
        if dep == "det" and word in QUANTIFIERS and head:
            for edge in view["edges"]:
                if (
                    edge["target"] != head
                    or edge.get("source_event")
                    or not any(
                        contains(ev, parent["evidence"]) for ev in edge["evidence"][1:]
                    )
                ):
                    continue
                edge["quantifier"] = {"force": QUANTIFIERS[word], "form": word}
                edge["evidence"].append(t["evidence"])
                for part in children[parent["id"]]:
                    event = anchor(part)
                    if (
                        part["dependency"] == "amod"
                        and part["pos"] == "VERB"
                        and event in nodes
                        and nodes[event]["kind"] == "event"
                    ):
                        edge.setdefault("restrictors", []).append(event)
                        nodes[event]["scope"].update(
                            modality="restrictor", governed_by=edge["source"]
                        )
        if (
            head
            and dep == "aux"
            and word == "should"
            and nodes[head]["kind"] == "event"
        ):
            scope = nodes[head]["scope"]
            scope["modal_marker"] = word
            if t["evidence"] not in nodes[head]["evidence"]:
                nodes[head]["evidence"].append(t["evidence"])
            if scope["modality"] == "asserted":
                scope["modality"] = "modal"
        if head and child and dep in {"relcl", "acl:relcl"}:
            link(head, "RELATIVE_CLAUSE", child, support)
        if dep == "prep" and word == "of" and head:
            for obj in children[t["id"]]:
                target = anchor(obj)
                if (
                    obj["dependency"] == "pobj"
                    and target
                    and parent["pos"] in {"NOUN", "PROPN"}
                ):
                    link(
                        head,
                        "NOMINAL_MODIFIER",
                        target,
                        support + [obj["evidence"]],
                        preposition=word,
                    )
                if (
                    obj["dependency"] == "pcomp"
                    and target
                    and nodes[target]["kind"] == "event"
                ):
                    link(
                        head,
                        "COMPLEMENT",
                        target,
                        support + [obj["evidence"]],
                        preposition=word,
                    )
                    if nodes[target]["scope"]["modality"] == "asserted":
                        nodes[target]["scope"].update(
                            modality="embedded", governed_by=head
                        )
        if dep == "advcl" and head and child:
            for marker in children[t["id"]]:
                relation = CONNECTIVES.get(marker["lemma"].casefold())
                if relation and marker["dependency"] in {"advmod", "mark"}:
                    link(head, relation, child, support + [marker["evidence"]])

    # Resolve modifier chains from their semantic head outward, including
    # degree/direction combinations. Record grammatical attachment separately
    # from an inferred focus associate, which can depend on prosody.
    modifiers = {}

    def attach(t, visiting):
        if t["id"] in modifiers:
            return modifiers[t["id"]]
        if (
            t["id"] in visiting
            or t["pos"] != "ADV"
            or t["dependency"] not in {"advmod", "neg"}
        ):
            return None
        parent = by_id.get(t["head"])
        while (
            parent and parent["pos"] == "SPACE" and parent["sentence"] == t["sentence"]
        ):
            parent = by_id.get(parent["head"])
        if not parent:
            return None
        head = anchor(parent) or attach(parent, visiting | {t["id"]})
        if not head:
            return None
        word = spans[t["evidence"]]["text"].casefold()
        lang = spans[t["evidence"]]["language"]
        if parent["dependency"] == "advcl" and word in CONNECTIVES:
            return None
        force = FOCUS.get(lang, {}).get(word)
        if force:
            modifier = lexical(
                t,
                "operator",
                force=force,
                associate="open" if head in events.get(parent["id"], ()) else "host",
            )
            role = "FOCUS_MARKER"
        else:
            modifier = lexical(t, "modifier")
            role = "NEGATION_CUE" if t["dependency"] == "neg" else "MODIFIER"
        support = [parent["evidence"], t["evidence"]]
        link(head, role, modifier, support)
        if lang == "en" and word == "then" and parent["dependency"] == "conj":
            earlier = anchor(by_id.get(parent["head"]))
            if earlier and nodes[earlier]["kind"] == nodes[head]["kind"] == "event":
                link(earlier, "BEFORE", head, [nodes[earlier]["evidence"][0], *support])
        modifiers[t["id"]] = modifier
        return modifier

    for t in tokens:
        attach(t, set())
    for edge in view["edges"]:
        if "scope" in edge and (owner := edge.get("source_event")):
            edge["scope"] = nodes[owner]["scope"].copy()
    return collect_evidence(view, full["evidence"])
