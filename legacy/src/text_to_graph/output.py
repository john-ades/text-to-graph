"""Public graph views shared by the HTTP endpoints and CLI."""

from collections import Counter
from dataclasses import dataclass

from .graph import DocumentGraph


@dataclass
class CompactGraph:
    nodes: list[dict]
    edges: list[dict]


@dataclass
class GroundedGraph(CompactGraph):
    revision: str
    evidence: list[dict]
    unresolved: list[dict]


@dataclass
class EnrichedCompactGraph(CompactGraph):
    enrichment: dict


@dataclass
class EnrichedGroundedGraph(GroundedGraph):
    enrichment: dict


def grounded_graph(graph):
    nodes = [
        n
        for n in graph.nodes
        if n["kind"] != "mention" and n.get("mapping_status") != "unparsed"
    ]
    visible = {n["id"] for n in nodes}
    origins = visible | {None}
    edges = [
        e
        for e in graph.edges
        if e["source"] in visible
        and e["target"] in visible
        and e.get("source_event") in origins
    ]
    unresolved = [
        r
        for r in graph.unresolved
        if r.get("event") in visible or r.get("mention") in visible
    ]
    spans = {
        s
        for record in [*nodes, *edges, *unresolved]
        for s in record.get("evidence", [])
    }
    return GroundedGraph(
        nodes,
        edges,
        graph.revision,
        [s for s in graph.evidence if s["id"] in spans],
        unresolved,
    )


# These scope fields refer to other graph nodes. If a node is hidden, retain
# the qualification without publishing a dangling ID.
SCOPE_LINKS = {
    "addressee": "addressed",
    "condition": "conditional",
    "reported_by": "reported",
    "attributed_to": "attributed",
    "governed_by": "embedded",
}


def _unresolved(node, ambiguous):
    return (
        node["id"] in ambiguous
        or node.get("reference_status") == "unresolved"
        or node.get("mapping_status") in {"unresolved", "unparsed"}
        or (node["kind"] == "event" and not node.get("canonical_id"))
    )


def _compact_record(record, fields, visible):
    result = {k: record[k] for k in fields if record.get(k) is not None}
    if scope := record.get("scope"):
        qualifiers = {}
        for key, value in scope.items():
            if key in SCOPE_LINKS and value is not None and value not in visible:
                qualifiers[SCOPE_LINKS[key]] = True
            elif value is not None:
                qualifiers[key] = value
        result["scope"] = qualifiers
    return result


def _compact(graph, ambiguous):
    nodes = [
        n
        for n in graph.nodes
        if n["kind"] != "mention" and not _unresolved(n, ambiguous)
    ]
    visible = {n["id"] for n in nodes}
    node_fields = ("id", "label", "kind", "canonical_id", "sense_id", "value", "unit")
    edge_fields = ("source", "predicate", "target", "source_event")
    return CompactGraph(
        [_compact_record(n, node_fields, visible) for n in nodes],
        [
            _compact_record(e, edge_fields, visible)
            for e in graph.edges
            if e["source"] in visible
            and e["target"] in visible
            and e["predicate"] not in {"MENTION_OF", "HAS_PART"}
            and (e.get("source_event") is None or e["source_event"] in visible)
        ],
    )


def _scope_label(scope, names):
    parts = []
    for key, value in scope.items():
        if value is None or (key, value) in {
            ("polarity", "positive"),
            ("modality", "asserted"),
        }:
            continue
        if value is True:
            parts.append(key)
        elif key in SCOPE_LINKS:
            parts.append(f"{key.replace('_', ' ')} {names[value]}")
        elif key in {"polarity", "modality"} and value != "unknown":
            parts.append(value)
        else:
            parts.append(f"{key}={value}")
    return f" [{', '.join(parts)}]" if parts else ""


def _diagram(graph, ambiguous):
    import networkx as nx

    display = nx.MultiDiGraph()
    names = {}
    for node in graph.nodes:
        # Keep labels on one terminal line, even when the source contains controls.
        surface = "".join(ch if ch.isprintable() else " " for ch in node["label"])
        kind = node.get("canonical_id") or node["kind"]
        label = f"{' '.join(surface.split())} ({kind})"
        if sense := node.get("sense_id"):
            label += f" [{sense}]"
        if _unresolved(node, ambiguous):
            label += " [unresolved]"
        names[node["id"]] = label
    counts = Counter(names.values())
    for key, name in names.items():
        if counts[name] > 1:
            names[key] = f"{name} [{key}]"

    for node in graph.nodes:
        key = node["id"]
        label = names[key] + _scope_label(node.get("scope", {}), names)
        display.add_node(key, label=label)
    for edge in graph.edges:
        label = edge["predicate"] + _scope_label(edge.get("scope", {}), names)
        display.add_edge(edge["source"], edge["target"], label=label)

    # Each edge appears once under its source, including loops and parallel
    # predicates. Terminal width does not grow with the number of participants.
    blocks = []
    for source, label in display.nodes(data="label"):
        links = list(display.out_edges(source, data="label"))
        if not links and display.in_degree(source):
            continue
        lines = [label]
        for i, (_, target, relation) in enumerate(links):
            branch = "└" if i == len(links) - 1 else "├"
            lines.append(f"  {branch}─ {relation} → {display.nodes[target]['label']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def present(
    graph: DocumentGraph,
    *,
    verbose: bool = False,
    pretty_print: bool = False,
    grounded: bool = False,
) -> DocumentGraph | CompactGraph | str:
    if verbose and not pretty_print:
        return graph
    ambiguous = {r["mention"] for r in graph.unresolved if r["kind"] == "identity"}
    view = (
        graph
        if verbose
        else grounded_graph(graph)
        if grounded
        else _compact(graph, ambiguous)
    )
    status = graph.profile.get("graphiti")
    if status and not verbose and not pretty_print:
        if grounded:
            return EnrichedGroundedGraph(**vars(view), enrichment=status)
        return EnrichedCompactGraph(**vars(view), enrichment=status)
    if not pretty_print:
        return view
    if status and pretty_print:
        return f"Graphiti {status['status']}\n" + (
            _diagram(view, ambiguous) or "No nodes or edges."
        )
    if not view.nodes:
        return "No nodes or edges." if verbose else "No resolved nodes or edges."
    return _diagram(view, ambiguous)
