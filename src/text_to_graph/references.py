"""Source-scoped evidence for revisable third-person references."""

import re

THIRD_PERSON = {"he", "she", "it", "they"}
PERSON = {"person", "man", "woman", "boy", "girl", "child", "adult"}
UNCERTAIN = re.compile(
    r"\b(may|might|maybe|could|would|if|possibly|perhaps|never|not|neither|"
    r"also|both|either|different|another|yesterday|tomorrow|last|previously|again)\b|n't\b|[?\"“”]",
    re.IGNORECASE,
)


OPTION_LOOKUP = """
MATCH (:TTGAlias {id:$alias})-[:TTG_NAMES]->(e:TTGEntity)
WHERE $identifier='' OR (e.namespace=$ns AND e.identifier=$identifier)
WITH e.id AS eid
MATCH (o:TTGReferenceOption {source:$sid,event:$event,entity:eid})
MATCH (m:TTGReference)-[:TTG_OPTION]->(o)
WHERE (m.frame=$frame OR ($verb<>'' AND m.verb=$verb))
AND NOT (:TTGDelta {id:$did})-[:TTG_MENTION]->(m)
RETURN DISTINCT m.id AS id,head([(m)-[:TTG_REFERS_TO]->(current) | current.id]) AS active,m.claims AS claims,eid AS entity LIMIT 2
"""


# Both branches seek a source-scoped composite index. Union before the LIMIT
# prevents two different prior events from being revised on a single assertion.
SPAN_OPTION_LOOKUP = """
MATCH (:TTGAlias {id:$alias})-[:TTG_NAMES]->(e:TTGEntity)
WHERE $identifier='' OR (e.namespace=$ns AND e.identifier=$identifier)
WITH e.id AS eid
CALL (eid) {
    MATCH (o:TTGReferenceOption {source:$sid,event:$event,entity:eid})
    MATCH (m:TTGReference)-[:TTG_OPTION]->(o)
    WHERE (m.frame=$frame OR ($verb<>'' AND m.verb=$verb))
      AND ($unary='' OR coalesce(m.unary,'')='' OR m.unary=$unary)
    RETURN m
    UNION
    MATCH (o:TTGReferenceOption {source:$sid,unary:$unary,entity:eid})
    WHERE $unary<>''
    MATCH (m:TTGReference)-[:TTG_OPTION]->(o)
    RETURN m
}
WITH DISTINCT eid,m WHERE NOT (:TTGDelta {id:$did})-[:TTG_MENTION]->(m)
RETURN m.id AS id,head([(m)-[:TTG_REFERS_TO]->(current) | current.id]) AS active,
    m.claims AS claims,eid AS entity LIMIT 2
"""


def event_roles(graph, node):
    concepts = {n.id: n.concept for n in graph.nodes}
    pairs = []
    for e in graph.edges:
        if e.target == node and re.fullmatch(r":ARG\d", e.role):
            pairs.append((concepts[e.source], e.role, e.source))
        elif e.source == node and re.fullmatch(r":ARG\d-of", e.role):
            pairs.append((concepts[e.target], e.role[:-3], e.target))
    return [(p, r, n) for p, r, n in pairs if re.search(r"-\d\d$", p)]


def participant_positions(graph, node):
    """Retain distinct argument positions, including a preposition's nominal object."""
    concepts = {n.id: n.concept for n in graph.nodes}
    positions = set()
    for edge in graph.edges:
        if edge.target != node:
            continue
        paths = [(edge.source, edge.role)]
        if re.fullmatch(r":op\d+", edge.role):
            paths.extend(
                (p.source, p.role + edge.role)
                for p in graph.edges
                if p.target == edge.source
            )
        for parent, role in paths:
            if re.search(r"-\d\d$", concepts[parent]) and concepts[parent] not in {
                "be-03",
                "equal-01",
                "identify-01",
                "name-01",
            }:
                positions.add((parent, role))
    return positions


def event_signature(graph, event_role, text):
    """Allow a sense variation only for the very same surface verb and unary role."""
    predicate, role, node = event_role
    lemma = predicate.rsplit("-", 1)[0]
    core = [
        e
        for e in graph.edges
        if (e.source == node and re.fullmatch(r":ARG\d", e.role))
        or (e.target == node and re.fullmatch(r":ARG\d-of", e.role))
    ]
    verb = ""
    if len(core) == 1 and re.fullmatch("[a-z]+", lemma) and text:
        # The same attested inflection must occur exactly once in each passage.
        stems = {lemma, lemma.removesuffix("e"), lemma + lemma[-1]}
        forms = {lemma} | {
            stem + suffix for stem in stems for suffix in ("s", "es", "ed", "ing")
        }
        found = [w for w in re.findall(r"[a-z]+", text.lower()) if w in forms]
        if len(found) == 1:
            verb = found[0]
    return lemma + role, predicate, verb


def initial(tx, mention, recent, refs, canonical_id):
    """Get independent grounded mentions and active pronominal dependencies."""
    rows = tx.run(
        """
        UNWIND $ids AS id MATCH (a:TTGMention {id:id})-[:TTG_REFERS_TO]->(e)
        RETURN a.id AS mention,a.kind AS kind,e.kind AS entity_kind,e.id AS entity
        ORDER BY id
    """,
        ids=sorted(set(recent + refs)),
    ).data()
    candidates = {}
    direct, dependent = set(), set()
    for row in rows:
        person = row["entity_kind"] in PERSON
        unknown_name = mention.anchor and row["entity_kind"] == "proper-name"
        if (mention.kind in {"he", "she"} and not (person or unknown_name)) or (
            mention.kind == "it" and person
        ):
            continue
        eid = row["entity"]
        candidates.setdefault(eid, []).append(row["mention"])
        if row["mention"] in refs:
            if row["kind"] in THIRD_PERSON:
                dependent.add(row["mention"])
            else:
                direct.add(row["mention"])
    chosen = (
        canonical_id if len(candidates) == 1 and canonical_id in candidates else None
    )
    # Keep a dependency only if this pronoun has no independently anchored witness.
    deps = sorted(dependent) if chosen and not direct else []
    return candidates, chosen, deps


def track(tx, mid, sid, did, segment, mention, candidates, eid, deps, signature):
    event, frame, verb = signature
    tx.run(
        """
        MATCH (m:TTGMention {id:$mid})-[:TTG_DECISION]->(r),
              (d:TTGDelta {id:$did})
        SET m:TTGReference, m.source=$sid,m.event=$event,m.frame=$frame,m.verb=$verb,m.unary=$unary,m.rev=0,m.state=$state,
            r.state=$state,r.commit_order=d.collection_order,r.source_start=$a,r.source_end=$b
        WITH m UNWIND $options AS opt MATCH (e:TTGEntity {id:opt.entity})
        CREATE (m)-[:TTG_OPTION]->(o:TTGReferenceOption {source:$sid,event:$event,unary:$unary,entity:e.id,mentions:opt.mentions})
        CREATE (o)-[:TTG_CANDIDATE_ENTITY]->(e)
    """,
        mid=mid,
        sid=sid,
        did=did,
        event=event,
        unary=mention.unary or None,
        frame=frame,
        verb=verb,
        options=[
            {"entity": e, "mentions": mids} for e, mids in sorted(candidates.items())
        ],
        state="resolved" if eid else "pending",
        a=segment.start + mention.start,
        b=segment.start + mention.end,
    ).consume()
    if deps:
        tx.run(
            """MATCH (m:TTGMention {id:$mid}) UNWIND $deps AS id
                  MATCH (a:TTGMention {id:id}) MERGE (m)-[:TTG_DEPENDS_ON]->(a)""",
            mid=mid,
            deps=deps,
        ).consume()


def revise(
    tx, mid, did, segment, witness, state, entity, reason, claims, assertion=None
):
    """Append a revision and atomically refresh the active projection."""
    tx.run(
        """
        MATCH (m:TTGReference {id:$mid}), (d:TTGDelta {id:$did})
        OPTIONAL MATCH (m)-[old:TTG_REFERS_TO|TTG_DEPENDS_ON]->()
        WITH m,d,collect(old) AS old_edges
        FOREACH (r IN old_edges | DELETE r)
        SET m.rev=m.rev+1,m.state=$state,m.claims=$claims
        CREATE (m)-[:TTG_DECISION]->(r:TTGDecision {revision:m.rev,state:$state,
            action:$action,entity:$eid,reason:$reason,evidence:$did,commit_order:d.collection_order,
            source_start:$a,source_end:$b,statement_start:$sa,statement_end:$sb,witness:$witness, claims:$claims,source:d.source,
            polarity:$polarity,modality:$modality,asserted_entity:$asserted_entity,tense:$tense,valid_time_text:$times,
            candidates:[(m)-[:TTG_OPTION]->(o) | o.entity]})
        WITH m OPTIONAL MATCH (e:TTGEntity {id:$eid})
        FOREACH (_ IN CASE WHEN e IS NULL THEN [] ELSE [1] END | CREATE (m)-[:TTG_REFERS_TO]->(e))
    """,
        mid=mid,
        did=did,
        eid=entity,
        claims=claims,
        state=state,
        action="link" if entity else "defer",
        reason=reason,
        witness=witness.node,
        asserted_entity=(assertion or entity) if witness.anchor and claims else None,
        tense=witness.tense or None,
        times=witness.time_spans or None,
        polarity="positive" if witness.anchor and claims else None,
        modality="asserted" if witness.anchor and claims else None,
        sa=segment.start,
        sb=segment.end,
        a=segment.start + witness.start,
        b=segment.start + witness.end,
    ).consume()


def reopen_dependants(tx, parent, did, segment, witness):
    queue = [parent]
    while queue:
        affected = tx.run(
            """
            MATCH (p:TTGMention {id:$parent})<-[dep:TTG_DEPENDS_ON]-(child:TTGReference)
            DELETE dep
            WITH DISTINCT child
            WHERE NOT (child)-[:TTG_DEPENDS_ON]->()
            RETURN child.id AS id
        """,
            parent=queue.pop(),
        ).value()
        for mid in affected:
            revise(
                tx,
                mid,
                did,
                segment,
                witness,
                "pending",
                None,
                "antecedent revised",
                [],
            )
            queue.append(mid)


def identifies_participant(before, after):
    """Recognize explicit focus on this span, including English cleft constructions."""
    if re.search(r"\bonly\s+(?:(?:the|a|an)\s+)?$", before, re.IGNORECASE):
        return True
    if re.match(
        r"\s+(?:was|is|were|are)\s+the\s+(?:one|ones)\s+(?:who|that|which)\b",
        after,
        re.IGNORECASE,
    ):
        return True
    return bool(
        re.search(r"\bit\s+(?:was|is)\s+(?:the\s+)?$", before, re.IGNORECASE)
        and re.match(r"\s+(?:who|that|which)\b", after, re.IGNORECASE)
    )


SINGLE_QUOTE = re.compile(r"(?:^|[\s(])['‘][^\n]+?['’](?=\s|[.,!?)]|$)")


def asserted(graph, text):
    return (
        bool(text)
        and not UNCERTAIN.search(text)
        and not SINGLE_QUOTE.search(text)
        and not any(a.role in {":polarity", ":mode"} for a in graph.attributes)
        and not re.search(
            r"\b(?:says?|said|thinks?|thought|believes?|believed|reportedly|allegedly|possibly|supposedly|must|should|will)\b|[‘’]\s*$",
            text,
            re.I,
        )
    )


def reconsider(tx, sid, did, segment, text, grounded, *, span_grounded=False):
    """Only a focused assertion about a uniquely identifiable prior event can revise it."""
    graph = segment.graph
    if not graph or not grounded or UNCERTAIN.search(text):
        return 0
    if span_grounded and (
        not asserted(graph, text) or any(m.time_spans for m, *_ in grounded)
    ):
        return 0
    if any(a.role in {":polarity", ":mode"} for a in graph.attributes):
        return 0
    concepts = {n.id: n.concept for n in graph.nodes}
    correction = bool(
        re.match(r"\s*(?:correction\b|actually\b|to correct\b)", text, re.IGNORECASE)
    )
    inspected = 0
    for witness, eid, refs, alias in grounded:
        before, after = text[: witness.start], text[witness.end :]
        named = re.search(
            r"\b(her|his|their|its) name (?:is|was)\s*$", before, re.IGNORECASE
        )
        if named and eid and refs:
            kind = {"her": "she", "his": "he", "their": "they", "its": "it"}[
                named[1].lower()
            ]
            prior = tx.run(
                """UNWIND $ids AS id MATCH (m:TTGReference {id:id,source:$sid,kind:$kind,state:'pending'})
                           WHERE NOT (m)-[:TTG_OPTION]->() RETURN DISTINCT m.id AS id LIMIT 2""",
                ids=refs,
                sid=sid,
                kind=kind,
            ).value()
            if len(prior) == 1:
                tx.run(
                    """MATCH (m:TTGReference {id:$id}), (e:TTGEntity {id:$eid}) CREATE (m)-[:TTG_OPTION]->
                          (:TTGReferenceOption {source:m.source,event:m.event,entity:$eid})-[:TTG_CANDIDATE_ENTITY]->(e)""",
                    id=prior[0],
                    eid=eid,
                ).consume()
                revise(
                    tx,
                    prior[0],
                    did,
                    segment,
                    witness,
                    "resolved",
                    eid,
                    "explicit identification",
                    [eid],
                )
            inspected += len(prior)
        if not identifies_participant(before, after) and not correction:
            continue
        for predicate, role, node in event_roles(graph, witness.node):
            if node != graph.root and not (
                correction
                and concepts[graph.root] == "correct-01"
                and any(
                    e.source == graph.root and e.target == node and e.role == ":ARG1"
                    for e in graph.edges
                )
            ):
                continue
            # Explicit dates and unrelated time modifiers do not identify the old event.
            times = [
                e.target for e in graph.edges if e.source == node and e.role == ":time"
            ]
            if any(
                not any(
                    e.source == t and concepts[e.target] in {"this", "that", "same"}
                    for e in graph.edges
                )
                for t in times
            ):
                continue
            event, frame, verb = event_signature(graph, (predicate, role, node), text)
            rows = tx.run(
                SPAN_OPTION_LOOKUP if span_grounded else OPTION_LOOKUP,
                unary=witness.unary,
                sid=sid,
                event=event,
                alias=alias,
                frame=frame,
                verb=verb,
                did=did,
                identifier=witness.identifier,
                ns=witness.namespace,
            ).data()
            inspected += len(rows)
            if len(rows) != 1:
                continue
            row = rows[0]
            eid = row["entity"]
            previous = row["claims"] or []
            claims = [eid] if correction else sorted(set(previous + [eid]))
            if claims == previous:
                continue
            active = claims[0] if len(claims) == 1 else None
            mid = row["id"]
            revise(
                tx,
                mid,
                did,
                segment,
                witness,
                "resolved" if active else "disputed",
                active,
                "explicit correction" if correction else "explicit event clarification",
                claims,
                assertion=eid,
            )
            if row["active"] and active != row["active"]:
                reopen_dependants(tx, mid, did, segment, witness)
    return inspected
