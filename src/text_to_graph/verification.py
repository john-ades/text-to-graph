"""Verify a proposed identity against an earlier source mention and its best rival."""

from .identity import compatible, words

# Articles, reporting boilerplate, and the mention itself carry little identity evidence.
CONTEXT_STOP = {
    "and",
    "or",
    "it",
    "this",
    "that",
    "was",
    "were",
    "they",
    "he",
    "she",
    "their",
    "with",
    "from",
    "said",
    "says",
    "would",
    "have",
    "who",
    "which",
    "for",
    "as",
    "had",
}


def witnesses(tx, candidates, mentions, did, start, scoped=None, *, readings=False):
    """Bound profile lookups by delta, even for very popular graph entities."""
    rows = tx.run(
        """
        CALL () {
            UNWIND $mentions AS id MATCH (m:TTGMention {id:id})
            MATCH (d:TTGDelta)-[:TTG_MENTION]->(m) RETURN d,m
            UNION
            UNWIND $profiles AS id MATCH (d:TTGDelta {id:id})-[:TTG_MENTION]->(m)
            RETURN d,m
            UNION
            UNWIND $scoped AS tag
            MATCH (e:TTGEntity {id:tag.entity})
            CALL (e,tag) {
                MATCH (e)<-[:TTG_REFERS_TO]-(m:TTGMention {namespace:tag.ns,identifier:tag.id})
                MATCH (d:TTGDelta)-[:TTG_MENTION]->(m)
                RETURN d,m ORDER BY d.collection_order,m.start LIMIT 1
            }
            RETURN d,m
        }
        WITH d,m WHERE d.id <> $did OR m.end <= $start
        OPTIONAL MATCH (m)-[:TTG_REFERS_TO]->(e:TTGEntity)
        MATCH (p:TTGPassage)-[:TTG_DELTA]->(d)
        RETURN m.id AS mention, e.id AS entity, m.surface AS surface, m.namespace AS namespace, m.identifier AS identifier, d.id AS delta,
               d.source AS source, d.sequence AS sequence, d.collection_order AS ord,
               d.start + CASE WHEN d.id=$did AND m.quote_end>$start THEN m.start ELSE coalesce(m.quote_start,m.start) END AS start,
               d.start + CASE WHEN d.id=$did AND m.quote_end>$start THEN m.end ELSE coalesce(m.quote_end,m.end) END AS end,
               d.start AS base,m.start AS local_start,m.end AS local_end,m.kind AS kind,
               m.readings AS readings,m.terms AS terms,m.embedded_name AS embedded,
               CASE WHEN $readings AND m.readings IS NULL AND e IS NOT NULL THEN
                 [(m)-[:TTG_ALIGNS]->(o) | o{.id,.concept,.roles,.vals,names:[(o)-[:TTG_ROLE {role:':name'}]->(n) | n{.roles,.vals}]}] ELSE [] END AS native,
               substring(p.text,d.start-p.base,d.end-d.start) AS sentence
        ORDER BY ord,start,end,mention
        """,
        readings=readings,
        mentions=list(mentions),
        scoped=[scoped] if scoped else [],
        did=did,
        start=start,
        profiles=sorted(
            {
                c[k]
                for c in candidates
                for k in ("first_delta", "latest_delta")
                if c.get(k)
            }
        ),
    ).data()
    return rows


def verify(m, eid, reason, candidates, rows, refs, scores, sid, did, sequence, text):
    """Only a supported verdict can publish a canonical link or update its profile."""
    allowed = {c["id"]: c for c in candidates if compatible(m, c)}
    alternatives = [
        r
        for r in rows
        if r["mention"] in scores
        and r["entity"] != eid
        and (r["entity"] in allowed or r["entity"] is None)
    ]
    rival = max(alternatives, key=lambda r: scores[r["mention"]], default=None)
    rival_score = max(0.0, scores[rival["mention"]] if rival else 0.0)
    tokens = words(text) - words(m.surface) - CONTEXT_STOP

    def distinguishing(row):
        if row["delta"] == did or row["sentence"] == text:
            return set()
        return tokens & (words(row["sentence"]) - words(row["surface"]))

    rivals = set().union(
        *(
            distinguishing(r)
            for r in rows
            if r["entity"] in allowed and r["entity"] != eid
        )
    )

    def support(row):
        return (
            row["mention"] in refs,
            scores.get(row["mention"], -1e9),
            len(distinguishing(row) - rivals),
            m.key == row["surface"].casefold(),
            row["ord"],
        )

    matching = [r for r in rows if r["entity"] == eid]
    if reason == "scoped identifier":
        matching = [
            r
            for r in matching
            if (r.get("namespace"), r.get("identifier")) == (m.namespace, m.identifier)
        ]
    witness = max(matching, key=support, default=None)
    record = {
        "verdict": "insufficient",
        "reason": "no distinguishing source evidence",
        "proposed_entity": eid,
        "null_score": 0.0,
    }
    competitor = max(
        (c for c in allowed.values() if c["id"] != eid),
        key=lambda c: c.get("cosine", 0.0),
        default=None,
    )
    if competitor:
        record["retrieval_rival"] = {
            "entity": competitor["id"],
            "cosine": competitor.get("cosine", 0.0),
        }
    if rival:
        record.update(
            rival_mention=rival["mention"],
            rival_entity=rival["entity"],
            rival_score=scores[rival["mention"]],
        )
    if not witness:
        return record
    record["witness"] = {
        k: witness[k] for k in ("mention", "delta", "source", "start", "end")
    }
    score = scores.get(witness["mention"])
    if score is not None:
        record.update(pair_score=score, margin=score - rival_score)
    previous_source = witness["source"] == sid
    record["scope"] = "within_source" if previous_source else "cross_source"
    aliases = [c for c in allowed.values() if m.key in c["keys"]]
    lexical = distinguishing(witness) - rivals
    method = None
    if reason == "scoped identifier":
        method = reason
    elif m.evidence_kind in {"function word", "quantity"}:
        record["reason"] = "phrase lacks a distinct referent"
    elif previous_source and witness["mention"] in refs:
        if score is not None and score > rival_score:
            method = "source pair beats rival and new entity"
        elif (
            score is None
            and m.named
            and len(aliases) == 1
            and m.key == witness["surface"].casefold()
            and lexical
            and (not rival or rival["surface"].casefold() != m.key)
        ):
            method = "repeated name and shared source context"
        elif reason == "unique preceding artifact in the same argument role":
            method = reason
        elif (
            score is None
            and rival_score == 0
            and (m.pronoun or m.named or len(aliases) == 1)
        ):
            method = "unique source-anchored coreference"
    elif previous_source and len(aliases) == 1:
        if m.evidence_kind == "time" and sequence - witness["sequence"] in {0, 1}:
            method = "repeated time expression in adjacent discourse"
        elif m.evidence_kind == "anaphoric predicate" and witness["delta"] == did:
            method = "explicit anaphoric predication"
        elif len(lexical) >= 2 and m.evidence_kind != "indefinite":
            method = "distinguishing words in separate passages"
    elif (
        not previous_source
        and len(lexical) >= 2
        and m.named
        and any(c["id"] == eid for c in aliases)
    ):
        method = "name and distinguishing cross-source evidence"
    if method:
        record.update(verdict="supported", reason=method)
    if lexical:
        record["distinguishing_words"] = sorted(lexical)
    return record


def corroborated_pronoun(tx, mention, eid, check, rows, refs, scores, source):
    """Test whether a high-scoring pending pronoun and the named witnesses agree."""
    from .interpretations import decode

    if mention.kind not in {"he", "she"} or check["verdict"] == "supported":
        return None
    same_source = [r for r in rows if r["source"] == source]
    named = [
        r
        for r in same_source
        if r["entity"] == eid
        and not r.get("embedded")
        and any(
            v.kind == "person"
            and v.form in {"name", "contextual surname", "enclosed person"}
            for v in decode(r)
        )
    ]
    if not any(v.form == "name" and " " in v.value for r in named for v in decode(r)):
        return None
    anchors = [
        r for r in named if r["mention"] in refs and scores.get(r["mention"], 0) > 0
    ]
    if len({r["delta"] for r in anchors}) < 2:
        return None
    witness = max(anchors, key=lambda r: scores[r["mention"]])
    score = scores[witness["mention"]]
    rivals = [
        r
        for r in same_source
        if r["entity"] != eid and scores.get(r["mention"], -1e9) >= score
    ]
    if not rivals or any(
        r["entity"] or r["kind"] != mention.kind or r["mention"] not in refs
        for r in rivals
    ):
        return None
    # A pending pronoun is a rival unless its own previously stored nominal
    # coreference anchors point exclusively to this same person.
    rival_ids = {r["mention"] for r in rivals}
    history = tx.run(
        """
        UNWIND $ids AS id MATCH (m:TTGMention {id:id})-[:TTG_DECISION]->(d:TTGDecision {revision:0})
        CALL (d) {
            UNWIND d.antecedents AS ref MATCH (a:TTGMention {id:ref})-[:TTG_REFERS_TO]->(e)
            WHERE NOT a.kind IN $pronouns RETURN collect(DISTINCT e.id) AS entities
        }
        RETURN m.id AS id,m.state AS state,entities""",
        ids=sorted(rival_ids),
        pronouns=["i", "we", "you", "he", "she", "it", "they"],
    ).data()
    if len(history) != len(rival_ids) or any(
        r["state"] != "pending" or set(r["entities"]) != {eid} for r in history
    ):
        return None
    return {
        **check,
        "verdict": "supported",
        "reason": "pending pronouns and distinct named witnesses agree",
        "scope": "within_source",
        "proposed_entity": eid,
        "pair_score": score,
        "margin": score - max(scores[r["mention"]] for r in rivals),
        "witness": {
            k: witness[k] for k in ("mention", "delta", "source", "start", "end")
        },
        "named_witnesses": sorted(r["mention"] for r in anchors),
        "corroborated_rivals": sorted(rival_ids),
    }
