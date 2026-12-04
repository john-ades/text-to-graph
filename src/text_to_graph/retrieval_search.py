"""AMR pattern search over a coherent, published graph-memory snapshot."""

from collections import defaultdict
from itertools import combinations
from math import exp

from .retrieval_graph import ARGUMENT, SENSE, project_delta
from .store import key


def _query(text, parser):
    document = parser(text)
    if hasattr(document, "to_dict"):
        document = document.to_dict()
    records = []
    summary = {"segments": [], "concepts": [], "edges": [], "attributes": []}
    for ordinal, segment in enumerate(document["segments"]):
        sentence = text[segment["start"] : segment["end"]]
        graph = segment.get("graph")
        segment_id = segment["id"]
        segment_info = {k: segment.get(k) for k in ("id", "start", "end", "status")}
        segment_info["root"] = graph["root"] if graph else None
        summary["segments"].append(segment_info)
        projected = project_delta(
            {
                "collection": "",
                "source_id": "",
                "delta_id": f"query-{ordinal}",
                "text": sentence,
                "segment": segment,
                "mentions": [],
            }
        )
        records.extend(projected)
        if graph:
            summary["edges"].extend(
                dict(edge, segment=segment_id) for edge in graph["edges"]
            )
        for record in projected:
            if record["kind"] != "concept":
                continue
            node = record["node"]
            summary["concepts"].append(
                {
                    "segment": segment_id,
                    "id": node["local"],
                    "concept": node["concept"],
                    "name": node["name"],
                }
            )
            summary["attributes"].extend(
                {
                    "segment": segment_id,
                    "source": node["local"],
                    "role": role,
                    "value": value,
                }
                for role, value in node["attributes"]
            )
    facts = [r for r in records if r["kind"] == "fact"]
    used_as_event = {
        a["occurrence_id"]
        for f in facts
        for a in f["roles"]
        if ARGUMENT.fullmatch(a["role"])
    }
    core = [
        f
        for f in facts
        if f["is_root"]
        or f["event"]["occurrence_id"] in used_as_event
        or len([a for a in f["roles"] if ARGUMENT.fullmatch(a["role"])]) != 1
        or not any(a["role"] == ":ARG0" for a in f["roles"])
    ]
    return records, core or facts, summary


def _terms(node):
    return {s.casefold().strip() for s in [node["name"], *node["surfaces"]] if s}


def _equivalent(left, right):
    return left["occurrence_id"] == right["occurrence_id"] or (
        left.get("entity_id") is not None
        and left["entity_id"] == right.get("entity_id")
    )


def _compatible(query, target):
    # Query mentions need lexical grounding before their role can count as matched.
    if query["name"] and query["name"].casefold() not in _terms(target):
        return False
    if query["concept"] not in {target["concept"], "amr-unknown"}:
        return False
    attributes = [a for a in query["attributes"] if a[0] != ":wiki"]
    return all(a in target["attributes"] for a in attributes) and set(
        query["modifiers"]
    ) <= set(target["modifiers"])


def _scope_matches(query, target):
    q, t = set(query), set(target)

    def restrictive(qualifier):
        return qualifier.startswith(
            (
                "('governed'",
                ":polarity=",
                ":mode=",
                ":condition=",
                ":purpose=",
                ":concession=",
            )
        )

    return q <= t and not any(restrictive(extra) for extra in t - q)


def _variables(fact):
    return {n["occurrence_id"] for n in [fact["event"], *fact["roles"]]}


def _tokens(node):
    yield ("occ", node["occurrence_id"])
    if node.get("entity_id"):
        yield ("entity", node["entity_id"])


def _alignment(query, fact, *, allow_alternate=False):
    """Return one structural alignment. Ambiguous roles are retained as missing."""
    if not allow_alternate and fact["predicate"] != query["predicate"]:
        return None
    bindings = {query["event"]["occurrence_id"]: [fact["event"]]}
    missing = []
    covered = []
    for qr in query["roles"]:
        allowed = [
            a for a in fact["roles"] if a["role"] == qr["role"] and _compatible(qr, a)
        ]
        label = f"{query['event']['local']} {qr['role']} {qr['local']}"
        variable = qr["occurrence_id"]
        if len(allowed) != 1 or (
            variable in bindings and not _equivalent(bindings[variable][0], allowed[0])
        ):
            missing.append(label)
            continue
        bindings.setdefault(variable, []).append(allowed[0])
        covered.append(label)
    if not _scope_matches(query["qualifiers"], fact["qualifiers"]):
        missing.append(f"{query['event']['local']} assertion scope")
    return bindings, covered, missing


def _assessment(queries, aligned):
    bindings, covered, missing = {}, [], []
    query_nodes = {}
    for query in queries:
        query_nodes.update(
            {n["occurrence_id"]: n for n in [query["event"], *query["roles"]]}
        )
        entry = aligned.get(query["id"])
        if entry is None:
            missing.append(f"{query['event']['local']} {query['predicate']}")
            continue
        local, matched, absent = entry
        covered.extend([f"{query['event']['local']} {query['predicate']}", *matched])
        missing.extend(absent)
        for variable, endpoints in local.items():
            previous = bindings.setdefault(variable, [])
            if previous and not _equivalent(previous[0], endpoints[0]):
                return None
            previous.extend(endpoints)
    for variable, actual in bindings.items():
        available = {d for endpoint in actual for d in endpoint["descriptors"]}
        missing.extend(
            f"{query_nodes[variable]['local']} {d}"
            for d in query_nodes[variable]["descriptors"]
            if d not in available
        )
    public = {
        query_nodes[var]["local"]: {
            "occurrence_ids": sorted({n["occurrence_id"] for n in nodes}),
            "entity_id": next((n["entity_id"] for n in nodes if n["entity_id"]), None),
        }
        for var, nodes in bindings.items()
    }
    return {
        "match_status": "partial" if missing else "supported",
        "covered": covered,
        "missing": missing,
        "bindings": public,
    }


def _search_seeds(index, collection, revision, models, inputs, limit, kinds):
    lanes = defaultdict(dict)
    inputs = list(dict.fromkeys(inputs))
    if hasattr(index, "search_many"):
        batches = index.search_many(
            collection, revision, inputs, models, limit=limit, kinds=kinds
        )
        if len(batches) != len(inputs):
            raise RuntimeError("Search returned misaligned seed batches")
    else:
        batches = (
            index.search(collection, revision, query, models, limit=limit, kinds=kinds)
            for query in inputs
        )
    for returned in batches:
        for lane, hits in returned.items():
            for rank, (rid, _) in enumerate(hits, 1):
                ranks = lanes[lane]
                ranks[rid] = min(rank, ranks.get(rid, rank))
    scores = defaultdict(float)
    for ranks in lanes.values():
        for rid, rank in ranks.items():
            scores[rid] += 1 / (60 + rank)
    return scores, {
        lane: sorted(ranks, key=lambda rid: (ranks[rid], rid))
        for lane, ranks in lanes.items()
    }


def _seed_inputs(text, records, queries):
    """Give native constraints their own searches, bounding the number of probes."""
    concepts = [r for r in records if r["kind"] == "concept"]
    edges = [r for r in records if r["kind"] == "triple"]
    names = [r["node"]["name"] for r in concepts if r["node"]["name"]]

    def edge_priority(record):
        role = record["edges"][0]["role"]
        if role == ":name":
            return 3
        if not any(SENSE.fullmatch(n["concept"]) for n in record["nodes"]):
            return 0
        return 2 if ARGUMENT.fullmatch(role) else 1

    def concept_priority(record):
        node = record["node"]
        qualified = (
            node["name"]
            or node["modifiers"]
            or node["descriptors"]
            or node["attributes"]
        )
        return (not qualified, bool(SENSE.fullmatch(node["concept"])))

    def take(strings, limit):
        return list(dict.fromkeys(strings))[:limit]

    edges.sort(key=edge_priority)
    concepts.sort(key=concept_priority)
    native_concepts = (
        r["text"]
        for r in concepts
        if r["node"]["concept"]
        not in {"name", "amr-unknown", "and", "or", "multi-sentence"}
    )
    return list(
        dict.fromkeys(
            [
                text,
                *take((q["text"] for q in queries), 4),
                *take(names, 4),
                *take((r["text"] for r in edges), 3),
                *take(native_concepts, 3),
            ]
        )
    )


def _priority(record, queries, seeds):
    matches = (
        [_alignment(q, record) for q in queries] if record["kind"] == "fact" else []
    )
    best = max(((len(a[1]), -len(a[2])) for a in matches if a), default=(-1, 0))
    return (-best[0], -best[1], -seeds.get(record["id"], 0), record["id"])


def _binary_projection(fact):
    """A display edge keeps the predicate occurrence and both native role references."""
    args = {
        role: [a for a in fact["roles"] if a["role"] == role]
        for role in (":ARG0", ":ARG1")
    }
    if not all(len(values) == 1 for values in args.values()):
        return None
    actor, other = args[":ARG0"][0], args[":ARG1"][0]
    edge = {
        "id": fact["id"],
        "event_id": fact["event"]["occurrence_id"],
        "source": actor["occurrence_id"],
        "predicate": fact["predicate"],
        "target": other["occurrence_id"],
        "role_ids": [actor["edge"]["id"], other["edge"]["id"]],
    }
    return (actor, other), edge


def _path(q1, f1, a1, q2, f2, a2, queries):
    shared = sorted(_variables(q1) & _variables(q2))
    if not shared or f1["id"] == f2["id"]:
        return None
    # Every joined variable must be explicitly bound on both sides by compatible evidence.
    for var in shared:
        if (
            var not in a1[0]
            or var not in a2[0]
            or not _equivalent(a1[0][var][0], a2[0][var][0])
        ):
            return None
    match = _assessment(queries, {q1["id"]: a1, q2["id"]: a2})
    if match is None:
        return None
    differences = [
        {
            "query_event": q["event"]["local"],
            "query_predicate": q["predicate"],
            "stored_predicate": f["predicate"],
            "fact_id": f["id"],
        }
        for q, f in ((q1, f1), (q2, f2))
        if q["predicate"] != f["predicate"]
    ]
    if differences:
        # Only predicate senses may differ on a proposed paraphrase. Keep all
        # role, name, descriptor, assertion scope and bridge checks above.
        if match["missing"]:
            return None
        match["match_status"] = "partial"
        match["predicate_differences"] = differences
        for d in differences:
            label = f"{d['query_event']} {d['query_predicate']}"
            match["covered"].remove(label)
            match["missing"].append(f"{label} (stored {d['stored_predicate']})")
    first, second = f1, f2
    support = {s["delta_id"]: s for f in (first, second) for s in f["evidence"]}
    path = dict(
        id=key("path", first["id"], second["id"]),
        kind="path",
        path_type="facts",
        collection=f1["collection"],
        text=first["text"] + " → " + second["text"],
        fact_ids=[first["id"], second["id"]],
        facts=[
            {
                k: f[k]
                for k in ("id", "predicate", "event", "roles", "qualifiers", "evidence")
            }
            for f in (first, second)
        ],
        evidence=list(support.values()),
        **match,
    )

    bridge = a1[0][shared[0]][0]
    path["bridge"] = {
        "occurrence_ids": sorted(
            {n["occurrence_id"] for a in (a1, a2) for n in a[0][shared[0]]}
        ),
        "entity_id": bridge["entity_id"],
    }
    left, right = _binary_projection(first), _binary_projection(second)
    if left and right:
        x = [i for i, node in enumerate(left[0]) if _equivalent(node, bridge)]
        y = [i for i, node in enumerate(right[0]) if _equivalent(node, bridge)]
        if len(x) == len(y) == 1:
            path["nodes"] = [left[0][1 - x[0]], bridge, right[0][1 - y[0]]]
            path["edges"] = [left[1], right[1]]
            path["forward"] = [x[0] == 1, y[0] == 0]
    return path


def _documents(records):
    for record in records:
        snippets = [
            s["text"]
            for s in record.get("evidence", [])
            if s.get("text") and s["text"] != record["text"]
        ]
        yield " ".join([record["text"], *snippets[:2]])


def _beam(records, prefix, models, limit, quality=None):
    """Score a large legal frontier before throwing away any of its extensions."""
    if len(records) <= limit:
        return records
    scores = models.rerank(prefix, list(_documents(records)))
    if len(scores) != len(records):
        raise RuntimeError("Traversal scorer returned misaligned scores")
    ranked = sorted(
        zip(scores, records),
        key=lambda pair: (
            quality(pair[1]) if quality else 0,
            -float(pair[0]),
            pair[1]["id"],
        ),
    )
    return [r for _, r in ranked[:limit]]


def _alternate_paths(queries, docs, search_facts, models, text, diagnostics):
    """Consider at most 12 × 12 neural fact pairs, retaining at most eight paths."""
    left, right = queries
    if not _variables(left) & _variables(right):
        return []
    options = []
    for query in queries:
        if not any(ARGUMENT.fullmatch(a["role"]) for a in query["roles"]):
            return []
        lanes = search_facts(query["text"])
        votes = defaultdict(float)
        for lane in ("dense", "colbert"):
            for rank, (rid, _) in enumerate(lanes.get(lane, []), 1):
                if rid in docs and docs[rid]["kind"] == "fact":
                    votes[rid] += 1 / (60 + rank)
        ranked = sorted(votes, key=lambda rid: (-votes[rid], rid))[:12]
        diagnostics[query["event"]["local"]] = ranked
        legal = []
        for rid in ranked:
            fact = docs[rid]
            aligned = _alignment(query, fact, allow_alternate=True)
            if aligned[1] and not aligned[2]:
                legal.append((fact, aligned))
        options.append(legal)
    proposals = []
    for f1, a1 in options[0]:
        for f2, a2 in options[1]:
            if (
                f1["predicate"] == left["predicate"]
                and f2["predicate"] == right["predicate"]
            ):
                continue
            path = _path(left, f1, a1, right, f2, a2, queries)
            if path:
                proposals.append(path)
    return _beam(proposals, text, models, 8, quality=lambda p: len(p["missing"]))


def _native_matches(query, triple):
    return (
        query["edges"][0]["role"] == triple["edges"][0]["role"]
        and _scope_matches(query["qualifiers"], triple["qualifiers"])
        and all(_compatible(q, n) for q, n in zip(query["nodes"], triple["nodes"]))
    )


def _native_paths(query_edges, docs, starts, query_text, models, seeds):
    """Bind consecutive native edges against the original endpoint orientations."""
    adjacency = defaultdict(set)
    for r in docs.values():
        if r["kind"] == "triple":
            for node in r["nodes"]:
                for token in _tokens(node):
                    adjacency[token].add(r["id"])
    first_edges = [
        docs[i]
        for i in sorted(starts, key=lambda i: (-seeds.get(i, 0), i))
        if docs[i]["kind"] == "triple"
    ]
    matches = {
        q["id"]: [r for r in first_edges if _native_matches(q, r)] for q in query_edges
    }
    for left, right in combinations(query_edges, 2):
        pairs = [
            (i, j)
            for i, x in enumerate(left["nodes"])
            for j, y in enumerate(right["nodes"])
            if x["occurrence_id"] == y["occurrence_id"]
        ]
        if len(pairs) != 1:
            continue
        li, ri = pairs[0]
        # A seed at either end can reveal the other edge.
        for forward in (True, False):
            first, more = (left, right) if forward else (right, left)
            start_pos, next_pos = (li, ri) if forward else (ri, li)
            for a in matches[first["id"]]:
                center = a["nodes"][start_pos]
                neighbors = {
                    rid for token in _tokens(center) for rid in adjacency[token]
                }
                legal = [
                    docs[rid]
                    for rid in sorted(neighbors)
                    if rid != a["id"]
                    and _native_matches(more, docs[rid])
                    and _equivalent(center, docs[rid]["nodes"][next_pos])
                ]
                prompt = f"{query_text} | Matched {a['text']} | Needed {more['text']}"
                for b in _beam(legal, prompt, models, 16):
                    l, r = (a, b) if forward else (b, a)
                    evidence = {
                        s["delta_id"]: s for item in (l, r) for s in item["evidence"]
                    }
                    covered = [left["text"], right["text"]]
                    missing = [
                        item["text"]
                        for item in query_edges
                        if item is not left and item is not right
                    ]
                    mapped = defaultdict(list)
                    required = {}
                    for q, t in ((left, l), (right, r)):
                        for qn, node in zip(q["nodes"], t["nodes"]):
                            mapped[qn["occurrence_id"]].append(node)
                            required[qn["occurrence_id"]] = qn
                    bindings = {}
                    for qid, nodes in mapped.items():
                        qn = required[qid]
                        desc = {v for n in nodes for v in n["descriptors"]}
                        missing.extend(
                            f"{qn['local']} {v}"
                            for v in qn["descriptors"]
                            if v not in desc
                        )
                        bindings[qn["local"]] = {
                            "occurrence_ids": sorted(
                                {n["occurrence_id"] for n in nodes}
                            ),
                            "entity_id": next(
                                (n["entity_id"] for n in nodes if n["entity_id"]), None
                            ),
                        }
                    yield {
                        "id": key("native-path", l["id"], r["id"], li, ri),
                        "kind": "path",
                        "path_type": "native",
                        "collection": l["collection"],
                        "text": l["text"] + " → " + r["text"],
                        "triple_ids": [l["id"], r["id"]],
                        "nodes": [
                            l["nodes"][1 - li],
                            l["nodes"][li],
                            r["nodes"][1 - ri],
                        ],
                        "edges": [l["edges"][0], r["edges"][0]],
                        "forward": [li == 1, ri == 0],
                        "evidence": list(evidence.values()),
                        "covered": covered,
                        "missing": missing,
                        "bindings": bindings,
                        "match_status": "partial" if missing else "supported",
                    }


def search_memory_impl(
    text, collection, k, *, repository, index, models, parser, revision=None, kinds=None
):
    if (
        not isinstance(text, str)
        or not text.strip()
        or not isinstance(collection, str)
        or not collection.strip()
    ):
        raise ValueError("Supply nonempty text and collection")
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("k must be an integer between 1 and 100")
    selected = set(kinds) if kinds is not None else None
    legal_kinds = {"concept", "episode", "fact", "triple", "path", "group", "procedure"}
    if selected is not None and (not selected or not selected <= legal_kinds):
        raise ValueError("Supply at least one valid memory kind")
    seed_kinds = None
    if selected:
        seed_kinds = selected - {"path"}
        if selected & {"fact", "triple", "path"}:
            seed_kinds |= {"concept", "episode", "fact", "triple"}
    generation, records = (
        repository.snapshot(collection, revision=revision)
        if revision is not None
        else repository.snapshot(collection)
    )
    all_records = records.values() if isinstance(records, dict) else records
    docs = {r["id"]: r for r in all_records if r["collection"] == collection}
    result = {
        "collection": collection,
        "indexed_revision": generation,
        "results": [],
        "query": {
            "text": text,
            "segments": [],
            "patterns": [],
            "concepts": [],
            "edges": [],
            "attributes": [],
        },
        "diagnostics": {
            "seeds": {},
            "seed_inputs": [],
            "candidate_ids": [],
            "path_candidate_ids": [],
            "predicate_seed_ids": {},
            "finalist_ids": [],
        },
    }
    if generation is None or not docs:
        return result
    qr, queries, query_graph = _query(text, parser)
    segments = query_graph["segments"]
    result["query"].update(query_graph, patterns=[q["text"] for q in queries])
    limit = max(30, k * 2)
    inputs = _seed_inputs(text, qr, queries)
    seeds, lanes = _search_seeds(
        index, collection, generation, models, inputs, limit, seed_kinds
    )
    diag = result["diagnostics"]
    diag["seed_inputs"] = inputs
    diag["seeds"] = lanes
    seeds = {rid: score for rid, score in seeds.items() if rid in docs}
    if not seeds:
        return result

    incident, by_delta = defaultdict(set), defaultdict(set)
    for fact in docs.values():
        if fact["kind"] == "fact":
            by_delta[fact["delta_id"]].add(fact["id"])
            for node in [fact["event"], *fact["roles"]]:
                for token in _tokens(node):
                    incident[token].add(fact["id"])

    def neighbors(node):
        return {rid for token in _tokens(node) for rid in incident[token]}

    def priority(rid):
        return _priority(docs[rid], queries, seeds)

    base = defaultdict(list)
    for rid in sorted(seeds, key=lambda rid: (-seeds[rid], rid)):
        base[docs[rid]["kind"]].append(rid)
    preliminary = {rid for ids in base.values() for rid in ids[:limit]}
    facts = set()
    if queries:
        for rid in preliminary:
            r = docs[rid]
            if r["kind"] == "fact":
                facts.add(rid)
                continue
            if r["kind"] == "concept":
                extensions = neighbors(r["node"])
            elif r["kind"] in {"episode", "triple"}:
                extensions = by_delta[r["delta_id"]]
            else:
                continue
            pool = [docs[i] for i in sorted(extensions)]
            selected_facts = _beam(
                pool,
                f"{text} | Starting from {r['text']}",
                models,
                8,
                quality=lambda record: _priority(record, queries, seeds)[:2],
            )
            facts.update(f["id"] for f in selected_facts)
    anchors = sorted(facts, key=priority)[:limit]
    preliminary.update(anchors)
    candidate = {}
    query_edges = [q for q in qr if q["kind"] == "triple"]
    for rid in preliminary:
        r = docs[rid]
        status = {
            "match_status": "related",
            "covered": [],
            "missing": [],
            "bindings": {},
        }
        if r["kind"] == "fact":
            attempts = [
                _assessment(queries, {q["id"]: a})
                for q in queries
                if (a := _alignment(q, r))
            ]
            if attempts:
                status = max(
                    attempts,
                    key=lambda a: (
                        a["match_status"] == "supported",
                        len(a["covered"]),
                        -len(a["missing"]),
                    ),
                )
        elif r["kind"] == "triple":
            for q in query_edges:
                if _native_matches(q, r):
                    missing = [t["text"] for t in query_edges if q is not t]
                    status = {
                        "match_status": "partial"
                        if missing or queries
                        else "supported",
                        "covered": [q["text"]],
                        "missing": missing,
                        "bindings": {
                            qn["local"]: {
                                "occurrence_ids": [n["occurrence_id"]],
                                "entity_id": n["entity_id"],
                            }
                            for qn, n in zip(q["nodes"], r["nodes"])
                        },
                    }
                    break
        elif r["kind"] == "concept":
            for q in qr:
                if q["kind"] == "concept" and _compatible(q["node"], r["node"]):
                    status = {
                        "match_status": "partial" if queries else "concept_match",
                        "covered": [q["text"]],
                        "missing": [],
                        "bindings": {},
                    }
                    break
        candidate[rid] = dict(r, **status)
        if r["kind"] == "fact" and (projection := _binary_projection(r)):
            nodes, edge = projection
            candidate[rid].update(nodes=list(nodes), edges=[edge])

    for q1, q2 in combinations(queries, 2):
        shared = _variables(q1) & _variables(q2)
        if not shared:
            continue
        for from_q, to_q in ((q1, q2), (q2, q1)):
            for rid in anchors:
                f = docs[rid]
                a = _alignment(from_q, f)
                if a is None or not all(var in a[0] for var in shared):
                    continue
                reachable = set.intersection(
                    *(neighbors(a[0][var][0]) for var in shared)
                )
                compatible = [
                    docs[i]
                    for i in reachable
                    if docs[i]["predicate"] == to_q["predicate"]
                ]
                prompt = f"{text} | Matched {f['text']} | Needed {to_q['text']}"
                for g in _beam(
                    compatible,
                    prompt,
                    models,
                    16,
                    quality=lambda r, target=to_q: len(_alignment(target, r)[2]),
                ):
                    other = _alignment(to_q, g)
                    if from_q is q1:
                        path = _path(q1, f, a, q2, g, other, queries)
                    else:
                        path = _path(q1, g, other, q2, f, a, queries)
                    if path:
                        old = candidate.get(path["id"])
                        if old is None or len(path["missing"]) < len(old["missing"]):
                            candidate[path["id"]] = path
    if selected is None or "path" in selected:
        if len(queries) == 2:

            def search_facts(pattern):
                return index.search(
                    collection, generation, pattern, models, limit=12, kinds={"fact"}
                )

            alternate = _alternate_paths(
                queries, docs, search_facts, models, text, diag["predicate_seed_ids"]
            )
            for path in alternate:
                candidate.setdefault(path["id"], path)
        start_edges = {rid for rid in preliminary if docs[rid]["kind"] == "triple"}
        anchor_deltas = {
            docs[rid]["delta_id"]
            for rid in preliminary
            if docs[rid]["kind"] in {"episode", "fact", "concept"}
        }
        start_edges.update(
            rid
            for rid, r in docs.items()
            if r["kind"] == "triple" and r["delta_id"] in anchor_deltas
        )
        for path in _native_paths(query_edges, docs, start_edges, text, models, seeds):
            candidate[path["id"]] = path
    for c in candidate.values():
        if c["match_status"] not in {"supported", "concept_match"}:
            continue
        uncertain = [
            f"query segment {s['id']} is {s['status']}"
            for s in segments
            if s.get("status") != "ok"
        ]
        if len(segments) > 1:
            uncertain.append("cross-sentence query coverage")
        uncertain.extend(
            f"source segment {e['delta_id']} is {e['parser_status']}"
            for e in c.get("evidence", [])
            if e.get("parser_status") not in {None, "ok"}
        )
        if uncertain:
            c.update(match_status="partial", missing=[*c["missing"], *uncertain])
    if selected is not None:
        candidate = {rid: c for rid, c in candidate.items() if c["kind"] in selected}
    diag["path_candidate_ids"] = sorted(
        rid for rid, c in candidate.items() if c["kind"] == "path"
    )
    diag["candidate_ids"] = sorted(candidate)

    if not candidate:
        return result

    def structural(c):
        if c["match_status"] == "supported":
            return 2.0
        if c["match_status"] == "concept_match" and c.get("node", {}).get("name"):
            return 1.25
        if c["kind"] in {"fact", "path"} and c["match_status"] == "partial":
            return (
                0.55 * len(c["covered"]) / max(1, len(c["covered"]) + len(c["missing"]))
            )
        return 0.0

    # Bound cross-encoder work while reserving a place for each search unit.
    groups = defaultdict(list)
    for c in candidate.values():
        groups[c["kind"]].append(c)
    finalists = []
    for values in groups.values():
        values.sort(key=lambda c: (-structural(c), -seeds.get(c["id"], 0), c["id"]))
        finalists.extend(values[: max(k, 8)])
    diag["finalist_ids"] = [c["id"] for c in finalists]
    values = models.rerank(text, list(_documents(finalists)))
    if len(values) != len(finalists):
        raise RuntimeError("Reranker returned misaligned scores")
    for c, val in zip(finalists, values):
        semantic = 1 / (1 + exp(-max(-80.0, min(80.0, float(val)))))
        c["score"] = structural(c) + semantic + seeds.get(c["id"], 0)
    finalists.sort(key=lambda c: (-c["score"], c["id"]))
    result["results"] = finalists[:k]
    for hit in result["results"]:
        hit.pop("dense_vector", None)
    return result
