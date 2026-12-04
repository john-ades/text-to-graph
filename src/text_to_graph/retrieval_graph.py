"""Project a stored sentence into searchable, source-grounded memory records."""

import re
from collections import defaultdict
from functools import cache

from penman.constant import evaluate

from .store import key

SENSE = re.compile(r".+-\d\d$")
ARGUMENT = re.compile(r":ARG\d+$")
SCOPED_ROLES = {
    ":condition",
    ":concession",
    ":purpose",
    ":time",
    ":frequency",
    ":duration",
    ":location",
    ":quant",
    ":degree",
    ":manner",
    ":extent",
}


def _literal(value):
    try:
        return str(evaluate(value))
    except (TypeError, ValueError):
        return str(value)


def _binding(mention):
    history = mention.get("decisions") or []
    decision = mention.get("resolution") or (history[-1] if history else {})
    if "state" in decision:
        return decision.get("entity") if decision["state"] == "resolved" else None
    if decision.get("action") in {"create", "link"}:
        return decision.get("entity")
    return None


def project_delta(delta):
    """Accept Store.read output, including historical and pre-span-grounding deltas."""
    did = delta["delta_id"]
    segment = delta["segment"]
    evidence = {k: delta[k] for k in ("source_id", "delta_id", "text")}
    evidence.update(
        start=segment["start"], end=segment["end"], parser_status=segment.get("status")
    )
    common = {
        "collection": delta["collection"],
        "source_id": delta["source_id"],
        "delta_id": did,
        "start": segment["start"],
        "end": segment["end"],
        "evidence": [evidence],
        "collection_order": delta.get("collection_order"),
        "parser_status": segment.get("status"),
    }
    records = [
        dict(
            common,
            id=did,
            kind="episode",
            text=delta["text"],
            observations=delta.get("claims", []),
        )
    ]
    graph = segment.get("graph")
    if not graph:
        return records

    by_id = {n["id"]: n["concept"] for n in graph["nodes"]}
    attributes, outgoing, incoming = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    for a in graph["attributes"]:
        attributes[a["source"]].append((a["role"], _literal(a["value"])))
    for i, edge in enumerate(graph["edges"]):
        outgoing[edge["source"]].append((i, edge["role"], edge["target"]))
        incoming[edge["target"]].append((i, edge["role"], edge["source"]))

    mentions = defaultdict(list)
    for mention in delta.get("mentions", []):
        if mention.get("node"):
            mentions[mention["node"]].append(mention)

    def names(local):
        operators = [
            (int(role[3:]), value)
            for _, edge_role, other in outgoing[local]
            if edge_role == ":name"
            for role, value in attributes[other]
            if re.fullmatch(r":op\d+", role)
        ]
        return " ".join(value for _, value in sorted(operators))

    endpoints = {}
    for local, concept in by_id.items():
        attached = mentions[local]
        identities = {_binding(m) for m in attached}
        eid = next(iter(identities)) if len(identities) == 1 else None
        name = names(local)
        endpoint = {
            "occurrence_id": key(did, local),
            "local": local,
            "concept": concept,
            "name": name,
            "entity_id": eid,
            "descriptors": sorted(
                {
                    by_id[parent]
                    for _, role, parent in incoming[local]
                    if role == ":ARG0"
                    and SENSE.fullmatch(by_id[parent])
                    and by_id[parent].rsplit("-", 1)[0] != concept
                    and len(
                        [r for _, r, _ in outgoing[parent] if ARGUMENT.fullmatch(r)]
                    )
                    == 1
                }
            ),
            "surfaces": sorted({m["surface"] for m in attached}),
            "attributes": [list(pair) for pair in attributes[local]],
        }
        endpoints[local] = endpoint
        words = [
            concept,
            name,
            *endpoint["surfaces"],
            *(v for _, v in attributes[local]),
        ]
        records.append(
            dict(
                common,
                id=endpoint["occurrence_id"],
                kind="concept",
                text=" ".join(w for w in words if w),
                node=endpoint,
            )
        )

    def describe(local):
        e = endpoints[local]
        return e["name"] or " ".join(
            [e["concept"], *(v for r, v in attributes[local] if r != ":wiki")]
        )

    def detail(local, seen):
        if local in seen or len(seen) >= 4:
            return describe(local)
        # Preserve ordered date components, possessives and participants of an embedded condition.
        children = [
            (role, detail(other, seen | {local}))
            for _, role, other in outgoing[local]
            if role != ":name"
        ]
        return repr(
            (describe(local).casefold(), sorted(attributes[local]), sorted(children))
        )

    for local, node in endpoints.items():
        node["modifiers"] = sorted(
            (role + "=" + detail(other, {local}))
            for _, role, other in outgoing[local]
            if role != ":name" and not ARGUMENT.fullmatch(role)
        )

    @cache
    def scope(local):
        qualifiers = set()
        for role, value in attributes[local]:
            if role != ":wiki":
                qualifiers.add(f"{role}={value.casefold()}")
        for _, role, other in outgoing[local]:
            if role in SCOPED_ROLES:
                qualifiers.add(f"{role}={detail(other, {local})}")
        # Follow all governing frames, retaining scope (including negated or attributed parents).
        stack = [local]
        visited = set()
        while stack:
            child = stack.pop()
            if child in visited:
                continue
            visited.add(child)
            for _, role, parent in incoming[child]:
                if parent == local or not (
                    SENSE.fullmatch(by_id[parent]) or role in {":condition", ":purpose"}
                ):
                    continue
                siblings = [
                    (r, describe(o).casefold())
                    for _, r, o in outgoing[parent]
                    if o != child and ARGUMENT.fullmatch(r)
                ]
                qualifiers.add(
                    repr(
                        (
                            "governed",
                            by_id[parent],
                            role,
                            sorted(attributes[parent]),
                            sorted(siblings),
                        )
                    )
                )
                stack.append(parent)
        return sorted(qualifiers)

    def source_scope(local):
        if SENSE.fullmatch(by_id[local]):
            return scope(local)
        # An attribute or name nested under a reported/planned event cannot turn
        # an asserted-looking two-edge slice into evidence of an actual event.
        qualifiers = {
            f"{r}={v.casefold()}"
            for r, v in attributes[local]
            if r in {":polarity", ":mode"}
        }
        pending = [local]
        visited = set()
        while pending:
            child = pending.pop()
            if child in visited:
                continue
            visited.add(child)
            for _, role, parent in incoming[child]:
                if role in {":condition", ":purpose"}:
                    qualifiers.add(f"{role}={by_id[parent]}")
                if SENSE.fullmatch(by_id[parent]):
                    qualifiers.update(scope(parent))
                else:
                    pending.append(parent)
        return sorted(qualifiers)

    for local, concept in by_id.items():
        parts = []
        event = endpoints[local]
        qualified = source_scope(local)
        for ordinal, role, other in outgoing[local]:
            target = endpoints[other]
            rid = key("role", did, ordinal)
            edge = {
                "id": rid,
                "source": event["occurrence_id"],
                "target": target["occurrence_id"],
                "role": role,
                "ordinal": ordinal,
            }
            records.append(
                dict(
                    common,
                    id=rid,
                    kind="triple",
                    text=f"{describe(local)} {role} {describe(other)}",
                    nodes=[event, target],
                    edges=[edge],
                    qualifiers=qualified,
                )
            )
            parts.append(dict(target, role=role, edge=edge))
        if SENSE.fullmatch(concept):
            rendering = [concept]
            rendering.extend(f"{p['role']} {describe(p['local'])}" for p in parts)
            rendering.extend(qualified)
            records.append(
                dict(
                    common,
                    id=key("fact", did, local),
                    kind="fact",
                    text=" | ".join(rendering),
                    event=event,
                    predicate=concept,
                    roles=parts,
                    qualifiers=qualified,
                    is_root=local == graph["root"],
                )
            )
    return records
