"""Neo4j persistence for source passages, native AMR occurrences, and identity decisions."""

import atexit
import hashlib
import json
import os
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from threading import Lock

from dotenv import dotenv_values
from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable, SessionExpired

from . import interpretations, references, verification
from .encoders import CHECKPOINTS
from .identity import NAME_ONLY_REASON, PRONOUNS, choose, cosine, words
from .setup import MODEL, REVISION


class StoreUnavailable(RuntimeError):
    pass


class SequenceConflict(ValueError):
    def __init__(self, expected):
        self.expected = expected
        super().__init__(
            f"Conflicting passage or out-of-order sequence. Expected sequence {expected}."
        )


def key(*items):
    return hashlib.sha256(
        json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


class Store:
    resolver_version = 1
    coref_revision = CHECKPOINTS["coref"][1]

    # Evaluation can disable either component independently on a v5 store.
    phrase_ablation = True
    verifier_ablation = True
    verify_profiles_only = False
    v5_policy = "baseline"
    cross_source_readings = True

    @property
    def use_readings(self):
        return self.resolver_version == 5 and self.v5_policy == "alternatives"

    @property
    def select_phrase(self):
        return self.resolver_version == 5 and self.phrase_ablation

    @property
    def verify_links(self):
        return self.resolver_version == 5 and self.verifier_ablation

    def __init__(self, driver, database="neo4j"):
        self.driver, self.database = driver, database
        self.ready = False
        self.schema_lock = Lock()

    def session(self):
        return self.driver.session(database=self.database)

    def setup(self):
        with self.schema_lock:
            if self.ready:
                return
            with self.session() as s:
                for label in (
                    "Collection",
                    "Source",
                    "Passage",
                    "Delta",
                    "Occurrence",
                    "Mention",
                    "Reference",
                    "Entity",
                    "Alias",
                    "ReadingKey",
                ):
                    s.run(
                        f"CREATE CONSTRAINT ttg_{label.lower()} IF NOT EXISTS FOR (n:TTG{label}) REQUIRE n.id IS UNIQUE"
                    ).consume()
                s.run("""CREATE CONSTRAINT ttg_scoped_id IF NOT EXISTS FOR (n:TTGEntity)
                         REQUIRE (n.collection,n.namespace,n.identifier) IS UNIQUE""").consume()
                s.run("""CREATE INDEX ttg_history IF NOT EXISTS FOR (n:TTGDelta)
                         ON (n.source,n.sequence,n.ordinal)""").consume()
                s.run("""CREATE FULLTEXT INDEX ttg_names IF NOT EXISTS FOR (n:TTGEntity)
                         ON EACH [n.scope,n.description,n.keys]""").consume()
                s.run("""CYPHER 25 CREATE VECTOR INDEX ttg_bge_v1 IF NOT EXISTS FOR (n:TTGEntity)
                         ON n.embedding WITH [n.collection] OPTIONS {indexConfig: {
                         `vector.dimensions`:384,`vector.similarity_function`:'cosine'}}""").consume()
                s.run("""CREATE INDEX ttg_reference_option IF NOT EXISTS FOR (o:TTGReferenceOption)
                         ON (o.source,o.event,o.entity)""").consume()
                if self.resolver_version in {4, 5}:
                    s.run("""CREATE INDEX ttg_reference_subject IF NOT EXISTS FOR (o:TTGReferenceOption)
                             ON (o.source,o.unary,o.entity)""").consume()
                    s.run("CALL db.awaitIndex('ttg_reference_subject',120)").consume()
                for index in ("ttg_names", "ttg_bge_v1", "ttg_reference_option"):
                    s.run("CALL db.awaitIndex($index,120)", index=index).consume()
            self.ready = True

    @staticmethod
    def lock(tx, collection):
        tx.run(
            """MERGE (c:TTGCollection {id:$collection})
                  SET c._writing=true REMOVE c._writing""",
            collection=collection,
        ).consume()

    def begin(self, tx, collection, source, sequence, text, *, with_policy=False):
        self.lock(tx, collection)
        sid = key(collection, source)
        pid = key(sid, sequence)
        pos = tx.run(
            """MATCH (c:TTGCollection {id:$c})
            MERGE (s:TTGSource {id:$sid}) ON CREATE SET s.name=$name,s.next=0,s.offset=0
            MERGE (c)-[:TTG_SOURCE]->(s) WITH s
            OPTIONAL MATCH (s)-[:TTG_PASSAGE]->(p:TTGPassage {id:$pid})
            RETURN s.next AS next, s.offset AS base,p.digest AS digest,
              p.base AS saved,p.written AS written,p.complete AS complete,
              p.resolver AS resolver,p.policy AS policy""",
            c=collection,
            sid=sid,
            name=source,
            pid=pid,
        ).single()
        digest = hashlib.sha256(text.encode()).hexdigest()
        if pos["digest"] is not None:
            if pos["digest"] != digest:
                raise SequenceConflict(pos["next"])
            receipt = (pid, sid, pos["saved"], pos["written"], pos["complete"])
            if not with_policy:
                return receipt
            version = pos["resolver"]
            if version is None:
                # Older partial passages have no policy stamp. Their first delta
                # determines the resolver for every remaining segment.
                values = tx.run(
                    "MATCH (d:TTGDelta {id:$id}) RETURN d.resolver", id=key(pid, 0)
                ).value()
                version = values[0] if values and values[0] else self.resolver_version
                if not pos["complete"]:
                    tx.run(
                        "MATCH (p:TTGPassage {id:$id}) SET p.resolver=$version,p.policy='baseline'",
                        id=pid,
                        version=version,
                    ).consume()
            return (*receipt, version, pos["policy"] or "baseline")
        if sequence != pos["next"]:
            raise SequenceConflict(pos["next"])
        tx.run(
            """MATCH (s:TTGSource {id:$sid})
            CREATE (s)-[:TTG_PASSAGE]->(:TTGPassage {id:$pid,sequence:$seq,text:$text,
            digest:$digest,base:$base,written:0,complete:false,resolver:$version,policy:$policy})""",
            sid=sid,
            pid=pid,
            seq=sequence,
            text=text,
            base=pos["base"],
            version=self.resolver_version,
            policy=self.v5_policy if self.resolver_version == 5 else "baseline",
            digest=digest,
        ).consume()
        receipt = (pid, sid, pos["base"], 0, False)
        return (
            (*receipt, self.resolver_version, self.v5_policy)
            if with_policy
            else receipt
        )

    @staticmethod
    def history(tx, sid, sequence, ordinal):
        rows = tx.run(
            """MATCH (d:TTGDelta {source:$sid})
            WHERE d.sequence < $seq OR (d.sequence=$seq AND d.ordinal < $ordinal)
            WITH d ORDER BY d.sequence DESC,d.ordinal DESC LIMIT 6
            MATCH (p:TTGPassage)-[:TTG_DELTA]->(d)
            RETURN substring(p.text,d.start-p.base,d.end-d.start) AS text,
              [(d)-[:TTG_MENTION]->(m) | m{id:coalesce(m.primary_id,m.id),.start,.end,.kind,.object}] AS mentions
            ORDER BY d.sequence,d.ordinal""",
            sid=sid,
            seq=sequence,
            ordinal=ordinal,
        ).data()
        # Cap recent context even if a preceding sentence exceeded the parser limit.
        length = 0
        for i in range(len(rows) - 1, -1, -1):
            length += len(rows[i]["text"]) + 1
            if length > 2000:
                return rows[i + 1 :]
        return rows

    @staticmethod
    def candidates(tx, collection, m, anchors, nearby, *, reading_ids=()):
        ids = dict.fromkeys((*anchors, *reading_ids))
        if m.namespace:
            exact = [
                row["entity"]
                for row in tx.run(
                    """MATCH (e:TTGEntity
                    {collection:$collection,namespace:$ns,identifier:$value})
                    RETURN e{.id,.kind,.keys,.description,.namespace,.identifier,.first_delta,.latest_delta} AS entity""",
                    collection=collection,
                    ns=m.namespace,
                    value=m.identifier,
                )
            ]
            if exact or not anchors:
                return exact
            # A later source-grounded ID may identify an already anchored entity.
            return [
                row["entity"]
                for row in tx.run(
                    """UNWIND $ids AS id
                MATCH (e:TTGEntity {id:id,collection:$collection}) WHERE e.namespace IS NULL
                RETURN e{.id,.kind,.keys,.description,.namespace,.identifier,.first_delta,.latest_delta} AS entity""",
                    ids=list(anchors),
                    collection=collection,
                )
            ]
        alias = key(collection, m.key)
        for row in tx.run(
            """MATCH (:TTGAlias {id:$alias})-[:TTG_NAMES]->(e:TTGEntity)
            RETURN e.id AS id ORDER BY id LIMIT 21""",
            alias=alias,
        ):
            ids[row["id"]] = None
        if not m.pronoun:
            terms = sorted(words(m.surface))[:12]
            if terms:
                query = (
                    "scope:"
                    + key(collection)
                    + " AND ("
                    + " OR ".join('description:"' + w + '"' for w in terms)
                    + ")"
                )
                for row in tx.run(
                    """CALL db.index.fulltext.queryNodes('ttg_names',$terms,{limit:20})
                                    YIELD node RETURN node.id AS id""",
                    terms=query,
                ):
                    ids[row["id"]] = None
            if m.query:
                for row in tx.run(
                    """CYPHER 25 MATCH (e:TTGEntity)
                    SEARCH e IN (VECTOR INDEX ttg_bge_v1 FOR $vec WHERE e.collection=$c LIMIT 20)
                    RETURN e.id AS id""",
                    vec=m.query,
                    c=collection,
                ):
                    ids[row["id"]] = None
            if nearby:
                for row in tx.run(
                    """UNWIND $ids AS id MATCH (:TTGEntity {id:id})<-[:TTG_REFERS_TO]-
                    (:TTGMention)<-[:TTG_MENTION]-(d:TTGDelta)-[:TTG_MENTION]->(:TTGMention)
                    -[:TTG_REFERS_TO]->(e:TTGEntity {collection:$c})
                    RETURN DISTINCT e.id AS id ORDER BY id LIMIT 20""",
                    ids=list(nearby),
                    c=collection,
                ):
                    ids[row["id"]] = None
        records = tx.run(
            """UNWIND $ids AS id MATCH (e:TTGEntity {id:id,collection:$c})
            RETURN e{.id,.kind,.keys,.description,.namespace,.identifier,.embedding,.first_delta,.latest_delta} AS e""",
            ids=list(ids),
            c=collection,
        )
        pool = []
        for row in records:
            c = row["e"]
            c["cosine"] = cosine(m.query, c.pop("embedding"))
            pool.append(c)
        return sorted(
            pool,
            key=lambda c: (
                c["id"] in anchors,
                c["id"] in reading_ids,
                m.key in c["keys"],
                c["cosine"],
                c["id"],
            ),
            reverse=True,
        )[:20]

    def append(
        self,
        tx,
        col,
        sid,
        pid,
        seq,
        ordinal,
        segment,
        mentions,
        rerank=None,
        coref=True,
        dense=True,
        raw=None,
    ):
        self.lock(tx, col)
        did = key(pid, ordinal)
        state = tx.run(
            "MATCH (p:TTGPassage {id:$pid}) RETURN p.written AS n", pid=pid
        ).single()["n"]
        if state > ordinal:
            return did
        if state != ordinal:
            raise RuntimeError("Passage progress changed before this delta")
        graph = segment.graph
        tx.run(
            """MATCH (p:TTGPassage {id:$pid}), (c:TTGCollection {id:$col})
            SET p.written=p.written+1,c.commits=coalesce(c.commits,0)+1
            CREATE (p)-[:TTG_DELTA]->(d:TTGDelta {id:$did,source:$sid,sequence:$seq,ordinal:$ord,
            segment:$segment,start:$start,end:$end,status:$status,model:$model,revision:$rev})
            SET d.detail=$detail,d.root=$root,d.collection_order=c.commits,d.resolver=$resolver,d.policy=$policy,d.coref=$coref,d.embedding=$embedding
            WITH c MATCH (s:TTGSource {id:$sid}) SET s.retrieval_dirty=c.commits""",
            pid=pid,
            did=did,
            sid=sid,
            seq=seq,
            ord=ordinal,
            col=col,
            segment=segment.id,
            start=segment.start,
            end=segment.end,
            status=segment.status,
            model=MODEL,
            rev=REVISION,
            resolver=self.resolver_version,
            policy=self.v5_policy if self.resolver_version == 5 else None,
            coref=self.coref_revision if coref else None,
            embedding=CHECKPOINTS["bge"][1] if dense else None,
            detail=segment.detail,
            root=graph.root if graph else None,
        ).consume()
        if graph:
            self.write_native_graph(tx, did, graph)
        if self.verify_links and raw is None:
            raw = tx.run(
                "MATCH (p:TTGPassage {id:$pid}) RETURN substring(p.text,$start-p.base,$length)",
                pid=pid,
                start=segment.start,
                length=segment.end - segment.start,
            ).single()[0]
        self.resolve_mentions(
            tx, col, did, segment, mentions, rerank, sid, coref, raw, seq
        )
        return did

    @staticmethod
    def write_native_graph(tx, did, graph):
        attrs = defaultdict(list)
        for i, a in enumerate(graph.attributes):
            attrs[a.source].append((i, a.role, a.value))
        nodes = [
            dict(
                id=key(did, n.id),
                local=n.id,
                concept=n.concept,
                ord=i,
                ai=[v[0] for v in attrs[n.id]],
                roles=[v[1] for v in attrs[n.id]],
                vals=[v[2] for v in attrs[n.id]],
            )
            for i, n in enumerate(graph.nodes)
        ]
        tx.run(
            """MATCH (d:TTGDelta {id:$did}) UNWIND $nodes AS n
            CREATE (d)-[:TTG_NODE]->(o:TTGOccurrence) SET o=n""",
            did=did,
            nodes=nodes,
        ).consume()
        edges = [
            dict(src=key(did, e.source), tgt=key(did, e.target), role=e.role, i=i)
            for i, e in enumerate(graph.edges)
        ]
        tx.run(
            """UNWIND $edges AS e MATCH (a:TTGOccurrence {id:e.src}),(b:TTGOccurrence {id:e.tgt})
                  CREATE (a)-[:TTG_ROLE {role:e.role,ordinal:e.i}]->(b)""",
            edges=edges,
        ).consume()

    def reading_candidates(self, tx, collection, sid, mention):
        keys = [
            key(collection, *k)
            for k in interpretations.lookup_keys(
                mention.readings, sid, self.cross_source_readings
            )
        ]
        rows = tx.run(
            """
            UNWIND $keys AS id MATCH (k:TTGReadingKey {id:id})
            CALL (k) {
              MATCH (k)-[h:TTG_SUGGESTS]->(e:TTGEntity)
              RETURN e.id AS entity,h.first AS first,h.latest AS latest ORDER BY entity LIMIT 21
            }
            RETURN id,entity,first,latest""",
            keys=keys,
        ).data()
        return (
            {r["entity"] for r in rows},
            {mid for r in rows for mid in (r["first"], r["latest"]) if mid},
            len({r["entity"] for r in rows}) > 20,
        )

    def index_readings(self, tx, col, sid, mid, eid, m, check):
        # Restrict an alias acquired through one interpretation to readings of
        # that same referent. Standalone descriptions remain local search cues.
        chosen = (check or {}).get("target_reading")
        readings = m.readings
        if chosen and chosen["form"] in {
            "definite description",
            "named complement",
            "calendar-month",
            "calendar-day",
            "place description",
            "predicated place",
        }:
            readings = [value for value in readings if value.form == chosen["form"]]
        keys = [
            key(col, *k)
            for k in interpretations.lookup_keys(
                readings, sid, self.cross_source_readings
            )
        ]
        tx.run(
            """
            MATCH (e:TTGEntity {id:$eid}) UNWIND $keys AS id
            MERGE (k:TTGReadingKey {id:id}) MERGE (k)-[h:TTG_SUGGESTS]->(e)
            ON CREATE SET h.first=$mid SET h.latest=$mid
        """,
            keys=keys,
            eid=eid,
            mid=mid,
        ).consume()

    def review_proposal(
        self,
        tx,
        m,
        action,
        eid,
        reason,
        candidates,
        refs,
        scores,
        hint_mentions,
        saturated,
        sid,
        did,
        sequence,
        raw,
        base,
    ):
        use = self.use_readings
        dependent = any(
            r.form in {"enclosed person", "contextual surname"} for r in m.readings
        )

        def pending(message):
            return (
                "defer",
                None,
                message,
                {
                    "verdict": "insufficient",
                    "reason": message,
                    "target": {
                        "source": sid,
                        "delta": did,
                        "start": base + m.start,
                        "end": base + m.end,
                    },
                },
            )

        if use and m.embedded_name and not m.namespace:
            return pending("part of a longer name")
        if use and saturated and not m.namespace:
            return pending("reading candidates exceed the verification limit")
        if not (eid and action == "link") and not (
            use and m.readings and candidates and not m.nonreferential
        ):
            return (
                pending("no earlier matching full person name")
                if dependent and not m.namespace
                else (action, eid, reason, None)
            )
        rows = verification.witnesses(
            tx,
            candidates,
            refs | scores.keys() | hint_mentions,
            did,
            m.start,
            {"entity": eid, "ns": m.namespace, "id": m.identifier}
            if reason == "scoped identifier"
            else None,
            readings=use,
        )
        check = None
        if eid and action == "link":
            check = verification.verify(
                m, eid, reason, candidates, rows, refs, scores, sid, did, sequence, raw
            )
        if use:
            interpretations.prepare_witnesses(rows, raw)
            if check and eid and m.pronoun:
                check = (
                    verification.corroborated_pronoun(
                        tx, m, eid, check, rows, refs, scores, sid
                    )
                    or check
                )
            if check and reason != "scoped identifier" and check.get("witness"):
                chosen = next(
                    r for r in rows if r["mention"] == check["witness"]["mention"]
                )
                if chosen.get("embedded") or not interpretations.compatible_complement(
                    m, chosen
                ):
                    check.update(
                        verdict="insufficient",
                        reason="earlier name has a different contextual reading",
                    )
                elif self.cross_source_readings and chosen["source"] != sid and m.named:
                    check.update(
                        verdict="insufficient",
                        reason="cross-source name requires independent source evidence",
                    )
            alternative = interpretations.reading_match(
                m,
                candidates,
                rows,
                sid,
                did,
                check,
                allow_cross=self.cross_source_readings,
                saturated=saturated,
            )
            if alternative:
                check = alternative
                if check["verdict"] == "supported":
                    action, eid, reason = (
                        "link",
                        check["proposed_entity"],
                        check["reason"],
                    )
            elif dependent and not m.namespace:
                return pending("no earlier matching full person name")
            if check:
                target = check.get("target_reading") or {"start": m.start, "end": m.end}
                check["target"] = {
                    "source": sid,
                    "delta": did,
                    "start": base + target["start"],
                    "end": base + target["end"],
                }
                if not check.get("retrieval_rival"):
                    rival = max(
                        (
                            c
                            for c in candidates
                            if c["id"] != check.get("proposed_entity")
                        ),
                        key=lambda c: c.get("cosine", 0),
                        default=None,
                    )
                    if rival:
                        check["retrieval_rival"] = {
                            "entity": rival["id"],
                            "cosine": rival.get("cosine", 0),
                        }
        if check and check["verdict"] != "supported" and not self.verify_profiles_only:
            return "defer", None, check["reason"], check
        return action, eid, reason, check

    def resolve_mentions(
        self, tx, col, did, segment, mentions, rerank, sid, coref, raw, sequence
    ):
        graph = segment.graph
        nearby = set()
        grounded = []
        local_positions = defaultdict(set)
        span_grounded = self.resolver_version in {4, 5}
        revisable = self.resolver_version in {3, 4, 5} and coref
        span_ids = {m.anchor: key(did, m.start, m.end) for m in mentions if m.anchor}

        def mention_id(ref):
            if ref in span_ids:
                return span_ids[ref]
            return key(did, ref) if ref.startswith(segment.id + ".") else ref

        for m in mentions:
            mid = span_ids[m.anchor] if span_grounded else key(did, m.node)
            refs = [mention_id(a) for a in m.antecedents]
            if span_grounded and m.variant:
                # The same head supports several observed extents. Keep identity on
                # the primary mention so revisions apply to every extent atomically.
                tx.run(
                    """
                    MATCH (d:TTGDelta {id:$did}), (head:TTGMention {id:$primary})
                    CREATE (d)-[:TTG_MENTION]->(m:TTGMention {id:$mid,primary_id:$primary,
                        surface:$surface,start:$a,end:$b,kind:$kind,head:$head,proposals:$proposals})
                    CREATE (m)-[:TTG_HEAD_MENTION]->(head)
                    """,
                    did=did,
                    mid=mid,
                    primary=key(did, *m.primary),
                    surface=m.surface,
                    a=m.start,
                    b=m.end,
                    kind=m.kind,
                    head=m.head,
                    proposals=m.proposals,
                ).consume()
                continue
            anchored = {
                r["id"]
                for r in tx.run(
                    """UNWIND $refs AS id MATCH (a:TTGMention {id:id})
                        -[:TTG_REFERS_TO]->(e) WHERE NOT $base_only OR NOT a.kind IN $pronouns RETURN DISTINCT e.id AS id""",
                    refs=refs,
                    base_only=revisable and not m.pronoun,
                    pronouns=list(references.THIRD_PERSON),
                )
            }
            hints, witnesses, saturated = set(), set(), False
            if self.use_readings and m.readings:
                hints, witnesses, saturated = self.reading_candidates(tx, col, sid, m)
                candidates = self.candidates(
                    tx, col, m, anchored, nearby, reading_ids=hints
                )
                saturated |= bool(hints - {c["id"] for c in candidates})
            else:
                candidates = self.candidates(tx, col, m, anchored, nearby)
            positions = (
                references.participant_positions(graph, m.node)
                if revisable and graph and not m.pronoun
                else set()
            )
            if positions and m.introduction and not m.named and not m.namespace:
                # Two fresh indefinite arguments can share a type and the entire embedding
                # context. Distinct slots in the same event keep their introductions apart.
                blocked = {
                    eid
                    for eid, prior in local_positions.items()
                    if any(a == b and x != y for a, x in positions for b, y in prior)
                }
                candidates = [c for c in candidates if c["id"] not in blocked]
                anchored -= blocked
            if revisable and not m.pronoun and not m.namespace:
                aliases = {c["id"] for c in candidates if m.key in c["keys"]}
                if aliases:
                    anchored &= aliases
            action, eid, reason = choose(m, candidates, anchored, rerank)
            if (
                span_grounded
                and action == "link"
                and not m.pronoun
                and eid not in anchored
                and reason
                in {
                    "distinctive contextual description",
                    "description and contextual similarity",
                }
                and not any(c["id"] == eid and m.key in c["keys"] for c in candidates)
            ):
                # A matching sentence embedding can describe two different
                # participants in that very sentence. Require independent evidence.
                if m.introduction:
                    action, eid, reason = (
                        "create",
                        None,
                        "distinct grounded introduction",
                    )
                else:
                    action, eid, reason = (
                        "defer",
                        None,
                        "context alone cannot identify this mention",
                    )
            if span_grounded and m.kind in {"i", "we", "you"} and not m.namespace:
                action, eid, reason = (
                    "defer",
                    None,
                    "speaker or addressee is ungrounded",
                )
            if m.nonreferential:
                action, eid, reason = "defer", None, "nonreferential use"
            tracked = (
                revisable and m.kind in references.THIRD_PERSON and not m.nonreferential
            )
            if tracked:
                recent = [mention_id(a) for a in m.recent]
                options, eid, deps = references.initial(tx, m, recent, refs, eid)
                if not eid:
                    action, reason = (
                        "defer",
                        "competing antecedents"
                        if len(options) > 1
                        else "unanchored pronoun",
                    )
            check = None
            if self.verify_links and not m.standalone_name:
                scores = {mention_id(k): v for k, v in m.pair_scores.items()}
                action, eid, reason, check = self.review_proposal(
                    tx,
                    m,
                    action,
                    eid,
                    reason,
                    candidates,
                    set(refs),
                    scores,
                    witnesses,
                    saturated,
                    sid,
                    did,
                    sequence,
                    raw,
                    segment.start,
                )
                if check and "pair_score" in check:
                    mapped = {mention_id(k): v for k, v in m.pair_alignment.items()}
                    check["alignment"] = mapped[check["witness"]["mention"]]
                if tracked and not eid:
                    deps = []
            if action == "create":
                eid = key("entity", mid)
                tx.run(
                    """MATCH (c:TTGCollection {id:$c}) CREATE (c)-[:TTG_ENTITY]->(e:TTGEntity {
                    id:$id,collection:$c,scope:$scope,kind:$kind,keys:[],description:$desc,initial:$desc,samples:1,first_delta:$did})
                    SET e.namespace=$ns,e.identifier=$ident,e.embedding=$vec""",
                    id=eid,
                    did=did,
                    c=col,
                    scope=key(col),
                    kind=m.kind,
                    desc=m.description,
                    ns=m.namespace or None,
                    ident=m.identifier or None,
                    vec=m.vector or None,
                ).consume()
            if (
                m.namespace
                and action == "link"
                and reason != "scoped identifier"
                and (not check or check["verdict"] == "supported")
            ):
                tx.run(
                    """MATCH (e:TTGEntity {id:$id}) WHERE e.namespace IS NULL
                    SET e.namespace=$ns,e.identifier=$value""",
                    id=eid,
                    ns=m.namespace,
                    value=m.identifier,
                ).consume()
            chosen = next((c for c in candidates if c["id"] == eid), {})
            profile_evidence = list(
                dict.fromkeys(
                    d
                    for d in (chosen.get("first_delta"), chosen.get("latest_delta"))
                    if d
                )
            )
            tx.run(
                """MATCH (d:TTGDelta {id:$did})
                OPTIONAL MATCH (o:TTGOccurrence {id:$occ})
                CREATE (d)-[:TTG_MENTION]->(m:TTGMention {id:$mid,surface:$surface,start:$a,end:$b,kind:$kind,object:$obj,namespace:$ns,identifier:$ident})
                SET m.head=$head,m.proposals=$proposals,m.nonreferential=$nonref,
                    m.quote_start=$qa,m.quote_end=$qb,m.readings=$readings,
                    m.terms=$terms,m.embedded_name=$embedded,m.standalone_name=$standalone
                FOREACH (_ IN CASE WHEN o IS NULL THEN [] ELSE [1] END |
                    CREATE (m)-[:TTG_ALIGNS {roles:$roles,method:$alignment_method}]->(o))
                CREATE (m)-[:TTG_DECISION]->(r:TTGDecision {action:$action,reason:$reason,entity:$eid,
                    evidence:$did,candidates:$ids,antecedents:$refs,profile_evidence:$profile,revision:0,verification:$check})
                FOREACH (_ IN CASE WHEN $v4 THEN [1] ELSE [] END |
                    SET r.commit_order=d.collection_order,r.source=d.source,
                        r.source_start=d.start+$a,r.source_end=d.start+$b,r.tense=$tense,
                        r.valid_time_text=$times,
                        r.state=CASE WHEN $nonref THEN 'nonreferential' WHEN $eid IS NULL THEN 'pending' ELSE 'resolved' END)""",
                did=did,
                v4=span_grounded,
                readings=json.dumps([asdict(v) for v in m.readings])
                if self.use_readings
                else None,
                terms=m.content_terms or None,
                embedded=m.embedded_name or None,
                standalone=m.standalone_name,
                qa=m.quote[0] if m.quote else None,
                qb=m.quote[1] if m.quote else None,
                check=json.dumps(check) if check else None,
                tense=m.tense or None,
                times=m.time_spans or None,
                occ=key(did, m.node) if m.node else None,
                roles=m.roles if span_grounded else [],
                alignment_method=m.alignment_method or None,
                head=m.head,
                proposals=m.proposals if span_grounded else None,
                nonref=m.nonreferential if span_grounded else None,
                ns=m.namespace or None,
                ident=m.identifier or None,
                refs=refs,
                profile=profile_evidence,
                mid=mid,
                surface=m.surface,
                a=m.start,
                b=m.end,
                kind=m.kind,
                obj=any(
                    e.target == m.node and e.role == ":ARG1"
                    for e in (graph.edges if graph else [])
                ),
                action=action,
                reason=reason,
                eid=eid,
                ids=sorted(options) if tracked else [c["id"] for c in candidates],
            ).consume()
            if tracked:
                roles = (
                    references.event_roles(graph, m.node) if graph and m.node else []
                )
                event = (
                    references.event_signature(graph, roles[0], raw)
                    if len(roles) == 1
                    else ("", "", "")
                )
                if span_grounded and (
                    not graph
                    or m.time_spans
                    or any(e.role == ":time" for e in graph.edges)
                    or not references.asserted(graph, raw)
                ):
                    event = ("", "", "")
                    m.unary = ""
                references.track(
                    tx, mid, sid, did, segment, m, options, eid, deps, event
                )
            if revisable and not m.pronoun:
                grounded.append((m, eid, refs, key(col, m.key)))
                if eid:
                    local_positions[eid].update(positions)
            if eid:
                nearby.add(eid)
                tx.run(
                    """MATCH (m:TTGMention {id:$mid}),(e:TTGEntity {id:$eid})
                    CREATE (m)-[:TTG_REFERS_TO]->(e)""",
                    mid=mid,
                    eid=eid,
                ).consume()
                if (
                    self.use_readings
                    and m.readings
                    and (not check or check["verdict"] == "supported")
                ):
                    self.index_readings(tx, col, sid, mid, eid, m, check)
                conditional_alias = self.use_readings and any(
                    r.form
                    in {
                        "enclosed person",
                        "contextual surname",
                        "named complement",
                        "definite description",
                        "place description",
                        "predicated place",
                        "calendar-month",
                        "calendar-day",
                    }
                    for r in m.readings
                )
                if (
                    not m.pronoun
                    and not conditional_alias
                    and (not check or check["verdict"] == "supported")
                ):
                    tx.run(
                        """MATCH (e:TTGEntity {id:$eid})
                        MERGE (a:TTGAlias {id:$alias}) ON CREATE SET a.name=$name
                        MERGE (a)-[:TTG_NAMES]->(e)
                        SET e.keys=CASE WHEN $name IN e.keys THEN e.keys ELSE e.keys+[$name] END""",
                        eid=eid,
                        alias=key(col, m.key),
                        name=m.key,
                    ).consume()
                    if action == "link" and m.vector:
                        tx.run(
                            """MATCH (e:TTGEntity {id:$eid})
                            WHERE coalesce(e.latest,'') <> $desc AND e.initial <> $desc
                            SET e.embedding=CASE WHEN e.embedding IS NULL THEN $vec ELSE
                              [i IN range(0,size($vec)-1) | (e.embedding[i]*e.samples+$vec[i])/(e.samples+1)] END,
                              e.samples=e.samples+1, e.latest=$desc,e.latest_delta=$did,e.description=e.initial+' '+$desc""",
                            eid=eid,
                            desc=m.description,
                            vec=m.vector,
                            did=did,
                        ).consume()
                if refs and not m.pronoun and not (anchored - {eid}) and not revisable:
                    self.revise(tx, refs, eid, did, m.kind)

        claims = []
        for m in mentions:
            if m.claim and span_grounded:
                props = dict(
                    m.claim,
                    source=sid,
                    start=segment.start + m.start,
                    end=segment.start + m.end,
                )
                for prop in ("speaker_start", "speaker_end"):
                    if props[prop] is not None:
                        props[prop] += segment.start
                claims.append({"mention": span_ids[m.anchor], "properties": props})
        if claims:
            tx.run(
                """MATCH (d:TTGDelta {id:$did})
                   UNWIND $claims AS row MATCH (m:TTGMention {id:row.mention})
                   CREATE (d)-[:TTG_CLAIM]->(claim:TTGClaim)-[:TTG_PARTICIPANT]->(m)
                   SET claim=row.properties,claim.commit_order=d.collection_order""",
                did=did,
                claims=claims,
            ).consume()

        if revisable and graph and grounded:
            if raw is None:
                raw = tx.run(
                    """MATCH (p:TTGPassage)-[:TTG_DELTA]->(d:TTGDelta {id:$id})
                         RETURN substring(p.text,d.start-p.base,d.end-d.start) AS text""",
                    id=did,
                ).single()["text"]
            inspected = references.reconsider(
                tx, sid, did, segment, raw, grounded, span_grounded=span_grounded
            )
            if inspected:
                tx.run(
                    "MATCH (d:TTGDelta {id:$id}) SET d.references_examined=$n",
                    id=did,
                    n=inspected,
                ).consume()

    @staticmethod
    def revise(tx, refs, eid, did, kind):
        tx.run(
            """UNWIND $refs AS id MATCH (m:TTGMention {id:id})-[:TTG_DECISION]->(old)
            WHERE NOT m:TTGReference AND old.action='defer' AND NOT (m)-[:TTG_REFERS_TO]->()
            AND coalesce(old.reason,'') <> $name_only
            AND (old.candidates=[] OR $eid IN old.candidates)
            AND (m.kind=$kind OR m.kind IN ['she','he','it','they','thing'])
            AND NOT coalesce(m.standalone_name, EXISTS {
                MATCH (p:TTGPassage)-[:TTG_DELTA]->(d)-[:TTG_MENTION]->(m)
                      -[:TTG_ALIGNS]->()-[:TTG_ROLE {role:':name'}]->()
                WHERE m.namespace IS NULL AND m.surface =~ $single_token
                  AND (substring(p.text,d.start-p.base,m.start)
                      + substring(p.text,d.start-p.base+m.end,d.end-d.start-m.end)) =~ $padding
            })
            MATCH (e:TTGEntity {id:$eid})
            CREATE (m)-[:TTG_REFERS_TO]->(e)
            CREATE (m)-[:TTG_DECISION]->(:TTGDecision {action:'link',reason:'later coreference evidence',
                evidence:$did,entity:$eid,revision:1,candidates:[$eid]})""",
            refs=refs,
            eid=eid,
            did=did,
            kind=kind,
            name_only=NAME_ONLY_REASON,
            single_token=r"(?U)\S+",
            padding=r"[^\p{L}\p{N}]*",
        ).consume()

    def finish(self, tx, col, sid, pid, seq, count):
        self.lock(tx, col)
        tx.run(
            """MATCH (s:TTGSource {id:$sid})-[:TTG_PASSAGE]->(p:TTGPassage {id:$pid})
            WHERE NOT p.complete AND p.written=$count SET s.next=$seq+1,s.offset=p.base+size(p.text),p.complete=true""",
            sid=sid,
            pid=pid,
            seq=seq,
            count=count,
        ).consume()

    def read(self, tx, did, as_of=None):
        if as_of is not None and (type(as_of) is not int or as_of < 0):
            raise ValueError("as_of must be a nonnegative collection commit order")
        row = tx.run(
            """MATCH (s:TTGSource)-[:TTG_PASSAGE]->(p)-[:TTG_DELTA]->(d:TTGDelta {id:$did})
            MATCH (c:TTGCollection)-[:TTG_SOURCE]->(s)
            RETURN d{.*} AS d,c.id AS collection,s.name AS source,
              substring(p.text,d.start-p.base,d.end-d.start) AS text""",
            did=did,
        ).single()
        if not row or (
            as_of is not None and (row["d"].get("collection_order") or 0) > as_of
        ):
            return None
        d = row["d"]
        nodes, attrs = [], []
        for r in tx.run(
            """MATCH (:TTGDelta {id:$did})-[:TTG_NODE]->(n) RETURN n ORDER BY n.ord""",
            did=did,
        ):
            n = r["n"]
            nodes.append(dict(id=n["local"], concept=n["concept"]))
            attrs.extend(
                (i, dict(source=n["local"], role=role, value=v))
                for i, role, v in zip(n["ai"], n["roles"], n["vals"])
            )
        edges = tx.run(
            """MATCH (:TTGDelta {id:$did})-[:TTG_NODE]->(a)-[r:TTG_ROLE]->(b)
            RETURN a.local AS source,r.role AS role,b.local AS target ORDER BY r.ordinal""",
            did=did,
        ).data()
        mentions = tx.run(
            """MATCH (d:TTGDelta {id:$did})-[:TTG_MENTION]->(m)
            OPTIONAL MATCH (m)-[:TTG_HEAD_MENTION]->(h)
            WITH d,m,coalesce(h,m) AS primary
            MATCH (primary)-[:TTG_DECISION]->(r)
            OPTIONAL MATCH (w:TTGDelta {id:r.evidence})
            WITH m,primary,r,coalesce(r.commit_order,w.collection_order,d.collection_order,0) AS published
            WHERE $cutoff IS NULL OR published <= $cutoff
            WITH m,primary,r ORDER BY r.revision
            WITH m,primary,collect(r{.*}) AS decisions
            RETURN m.id AS id,m.surface AS surface,m.start AS start,m.end AS end,m.head AS head,
            m.proposals AS proposals,m.primary_id AS primary_id, primary.quote_start AS qa, primary.quote_end AS qb,primary.nonreferential AS nonreferential,
            [(primary)-[a:TTG_ALIGNS]->(o) | {node:o.local,roles:coalesce(a.roles,[]),method:a.method}] AS alignments,
            primary.namespace AS namespace,primary.identifier AS identifier,
            [(primary)-[:TTG_OPTION]->(opt)-[:TTG_CANDIDATE_ENTITY]->(e)
                WHERE $cutoff IS NULL OR opt.entity IN coalesce(last(decisions).candidates,[]) |
                {entity:e.id,kind:e.kind,aliases:CASE WHEN $cutoff IS NULL THEN e.keys ELSE [] END,
                 mentions:opt.mentions}] AS options,
            decisions ORDER BY start,end""",
            did=did,
            cutoff=as_of,
        ).data()
        for mention in mentions:
            qa, qb = mention.pop("qa"), mention.pop("qb")
            if qa is not None:
                mention["quotation"] = [d["start"] + qa, d["start"] + qb]
            for decision in mention["decisions"]:
                if decision.get("verification"):
                    decision["verification"] = json.loads(decision["verification"])
            options = mention.pop("options")
            alignments = mention["alignments"]
            mention["node"] = alignments[0]["node"] if len(alignments) == 1 else None
            if d.get("resolver") in {4, 5}:
                for alignment in alignments:
                    alignment["edges"] = [
                        dict(ordinal=i, **edges[i]) for i in alignment["roles"]
                    ]
            else:
                for field in (
                    "alignments",
                    "head",
                    "proposals",
                    "primary_id",
                    "nonreferential",
                ):
                    mention.pop(field, None)
            if as_of is not None and options:
                # Current entity keys may include aliases first observed after the cutoff.
                aliases = tx.run(
                    """
                    UNWIND $ids AS eid
                    MATCH (e:TTGEntity {id:eid})<-[:TTG_REFERS_TO]-(a:TTGMention)<-[:TTG_MENTION]-(d:TTGDelta)
                    WHERE d.collection_order <= $cutoff AND NOT a.kind IN $pronouns
                    MATCH (a)-[:TTG_DECISION]->(r {revision:0})
                    WHERE r.entity=eid
                    RETURN eid,collect(DISTINCT a.surface) AS names""",
                    ids=[o["entity"] for o in options],
                    cutoff=as_of,
                    pronouns=list(PRONOUNS),
                ).data()
                names = {
                    r["eid"]: sorted(
                        {" ".join(n.casefold().split()) for n in r["names"]}
                    )
                    for r in aliases
                }
                for option in options:
                    option["aliases"] = names.get(option["entity"], [])
            if d.get("resolver") in {4, 5}:
                for option in options:
                    option["aliases"] = sorted(option["aliases"])
            latest = mention["decisions"][-1]
            if "state" in latest:
                mention["resolution"] = {
                    k: latest.get(k)
                    for k in ("state", "entity", "candidates", "revision")
                }
                mention["resolution"]["options"] = sorted(
                    options, key=lambda x: x["entity"]
                )
            mention["source_start"] = d["start"] + mention["start"]
            mention["source_end"] = d["start"] + mention["end"]
        return dict(
            delta_id=did,
            collection=row["collection"],
            source_id=row["source"],
            sequence=d["sequence"],
            text=row["text"],
            model=d["model"],
            model_revision=d["revision"],
            collection_order=d.get("collection_order"),
            resolver_version=d.get("resolver"),
            resolver_policy=(d.get("policy") or "baseline")
            if d.get("resolver") == 5
            else None,
            coref_revision=d.get("coref"),
            embedding_revision=d.get("embedding"),
            mentions=mentions,
            **(
                {
                    "claims": tx.run(
                        """MATCH (:TTGDelta {id:$did})-[:TTG_CLAIM]->(c)-[:TTG_PARTICIPANT]->(m)
                                  RETURN c{.*,mention:m.id} AS claim ORDER BY c.start,c.end""",
                        did=did,
                    ).value()
                }
                if d.get("resolver") in {4, 5}
                else {}
            ),
            segment=dict(
                id=d["segment"],
                start=d["start"],
                end=d["end"],
                status=d["status"],
                detail=d.get("detail"),
                graph=dict(
                    root=d["root"],
                    nodes=nodes,
                    edges=edges,
                    attributes=[a for _, a in sorted(attrs)],
                )
                if nodes
                else None,
            ),
        )


@lru_cache(maxsize=1)
def configured_store():
    from pathlib import Path

    cfg = {**dotenv_values(Path.cwd() / ".env"), **os.environ}
    if not cfg.get("NEO4J_PASSWORD"):
        raise StoreUnavailable(
            "Set NEO4J_USERNAME and NEO4J_PASSWORD in the environment or project .env"
        )
    driver = GraphDatabase.driver(
        cfg.get("NEO4J_URI", "bolt://127.0.0.1:7687"),
        auth=(cfg.get("NEO4J_USERNAME", "neo4j"), cfg["NEO4J_PASSWORD"]),
    )
    try:
        driver.verify_connectivity()
    except (ServiceUnavailable, SessionExpired, AuthError) as exc:
        driver.close()
        raise StoreUnavailable("Could not authenticate or connect to Neo4j") from exc
    store = Store(driver, cfg.get("NEO4J_DATABASE", "neo4j"))
    version = str(cfg.get("TTG_RESOLVER_VERSION", store.resolver_version))
    if version not in {"1", "3", "4", "5"}:
        driver.close()
        raise ValueError("TTG_RESOLVER_VERSION must be 1, 3, 4, or 5")
    policy = cfg.get("TTG_V5_POLICY", "baseline")
    if policy not in {"baseline", "alternatives"}:
        driver.close()
        raise ValueError("TTG_V5_POLICY must be baseline or alternatives")
    store.resolver_version = int(version)
    store.v5_policy = policy if version == "5" else "baseline"
    atexit.register(driver.close)
    return store
