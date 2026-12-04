"""Versioned retrieval publications. Readers pin one immutable collection generation."""

import json
from uuid import uuid4

from .store import key

# Changing the projection or its sentence encoder requires a fresh set of blocks.
FORMAT = "amr-memory-2-bge-small-en-v1.5-abit-1.1.0"
LEASE_SECONDS = 180


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class Repository:
    def __init__(self, store):
        self.store = store
        self.ready = False

    def setup(self):
        if self.ready:
            return
        with self.store.session() as session:
            for label in ("State", "Generation", "Block", "Record", "Vector"):
                session.run(
                    f"CREATE CONSTRAINT ttg_retrieval_{label.lower()} IF NOT EXISTS "
                    f"FOR (n:TTGRetrieval{label}) REQUIRE n.id IS UNIQUE"
                ).consume()
            session.run(
                "CREATE INDEX ttg_public_group_id IF NOT EXISTS "
                "FOR (n:TTGEpisodeGroup) ON (n.record_id)"
            ).consume()
        self.ready = True

    def read(self, fn, *args):
        with self.store.session() as s:
            return s.execute_read(fn, *args)

    def write(self, fn, *args):
        with self.store.session() as s:
            return s.execute_write(fn, *args)

    def collections(self):
        return self.read(
            lambda tx: tx.run("""
            MATCH (c:TTGCollection) RETURN c.id AS name
            UNION MATCH (p:Procedure) WHERE p.collection IS NOT NULL RETURN p.collection AS name
            UNION MATCH (s:TTGRetrievalState) RETURN s.id AS name
        """).value()
        )

    @staticmethod
    def _inputs(tx, collection):
        # A concurrent publish after this base read invalidates our claim.
        published = tx.run(
            """
            MATCH (s:TTGRetrievalState {id:$c})
            OPTIONAL MATCH (g:TTGRetrievalGeneration {id:s.current})
            RETURN s.current AS generation,g.manifest AS manifest,g.watermark AS watermark,
                   s.owner AS owner,s.last_error AS error
        """,
            c=collection,
        ).single()
        # Neo4j uses read-committed isolation. Fix the ceiling before discovering
        # source heads, including when a writer commits between our reads.
        order = tx.run(
            "MATCH (c:TTGCollection {id:$c}) RETURN coalesce(c.commits,0)", c=collection
        ).value()
        cutoff = order[0] if order else 0
        sources = tx.run(
            """
            MATCH (c:TTGCollection {id:$c})-[:TTG_SOURCE]->(s)
            OPTIONAL CALL (s) {
                WITH s WHERE s.retrieval_dirty IS NULL OR s.retrieval_dirty > $cutoff
                MATCH (s)-[:TTG_PASSAGE]->()-[:TTG_DELTA]->(d)
                WHERE coalesce(d.collection_order,0) <= $cutoff
                RETURN coalesce(d.collection_order,0) AS historical
                ORDER BY d.sequence DESC, d.ordinal DESC LIMIT 1
            }
            WITH s,CASE WHEN s.retrieval_dirty <= $cutoff THEN s.retrieval_dirty
                        ELSE historical END AS version
            WHERE version IS NOT NULL
            RETURN s.name AS source,version
        """,
            c=collection,
            cutoff=cutoff,
        ).data()
        procs = tx.run(
            """
            MATCH (p:Procedure {collection:$c})
            WITH properties(p) AS p
            RETURN p.id AS id,p.name AS name,p.text AS text,
                   p.preconditions AS preconditions,p.steps AS steps
            ORDER BY id
        """,
            c=collection,
        ).data()
        ids = set()
        for p in procs:
            for field in ("id", "name", "text"):
                if not isinstance(p[field], str) or not p[field].strip():
                    raise ValueError(
                        f"Procedure in collection {collection!r} requires a string {field}"
                    )
            if p["id"] in ids:
                raise ValueError(
                    f"Duplicate Procedure id {p['id']!r} in collection {collection!r}"
                )
            ids.add(p["id"])
            for field in ("preconditions", "steps"):
                items = p[field] if p[field] is not None else []
                if not isinstance(items, list) or not all(
                    isinstance(t, str) for t in items
                ):
                    raise ValueError(
                        f"Procedure {p['id']!r} requires an ordered string list for {field}"
                    )
                p[field] = items
        previous = (
            json.loads(published["manifest"])
            if published and published["manifest"]
            else {}
        )
        versions = {"s:" + s["source"]: str(s["version"]) for s in sources}
        if procs:
            versions["p"] = key(procs)
        return {
            "collection": collection,
            "target": versions,
            "previous": previous,
            "procedures": procs,
            "order": cutoff,
            "revision": published["generation"] if published else None,
            "indexed_order": (published["watermark"] or 0) if published else 0,
            "owner": published["owner"] if published else None,
            "error": published["error"] if published else None,
        }

    def inputs(self, collection):
        return self.read(self._inputs, collection)

    @staticmethod
    def changed(data):
        return sorted(
            k
            for k in data["target"].keys() | data["previous"].keys()
            if k not in data["target"]
            or data["previous"].get(k, {}).get("version") != [FORMAT, data["target"][k]]
        )

    def progress(self, collection):
        data = self.inputs(collection)
        changed = self.changed(data)
        return {
            "collection": collection,
            "revision": data["revision"],
            "indexed_order": data["indexed_order"],
            "latest_order": data["order"],
            "pending": bool(changed),
            "pending_sources": [k[2:] for k in changed if k.startswith("s:")],
            "procedures_changed": "p" in changed,
            "last_error": data["error"],
        }

    def claim(self, collection, previous):
        token = uuid4().hex

        def take(tx):
            return tx.run(
                """
                MERGE (s:TTGRetrievalState {id:$c}) SET s._lock=true REMOVE s._lock
                WITH s WHERE coalesce(s.current,'')=coalesce($prev,'')
                  AND (s.owner IS NULL OR s.expires <= timestamp())
                WITH s,s.owner AS abandoned
                SET s.owner=$token,s.expires=timestamp()+$lease
                RETURN abandoned
            """,
                c=collection,
                prev=previous,
                token=token,
                lease=LEASE_SECONDS * 1000,
            ).single()

        result = self.write(take)
        return (token, result["abandoned"]) if result else (None, None)

    def renew(self, collection, token):
        def renew(tx):
            return (
                tx.run(
                    """
                MATCH (s:TTGRetrievalState {id:$c}) SET s._lock=true REMOVE s._lock
                WITH s WHERE s.owner=$token SET s.expires=timestamp()+$lease RETURN s.owner
            """,
                    c=collection,
                    token=token,
                    lease=LEASE_SECONDS * 1000,
                ).single()
                is not None
            )

        return self.write(renew)

    def release(self, collection, token, error):
        self.write(
            lambda tx: tx.run(
                """
            MATCH (s:TTGRetrievalState {id:$c}) SET s._lock=true REMOVE s._lock
            WITH s WHERE s.owner=$token SET s.last_error=$error REMOVE s.owner,s.expires
        """,
                c=collection,
                token=token,
                error=error,
            ).consume()
        )

    def deltas(self, collection, source, head, cutoff):
        def read(tx):
            ids = tx.run(
                """
                MATCH (:TTGCollection {id:$c})-[:TTG_SOURCE]->(s:TTGSource {name:$source})
                      -[:TTG_PASSAGE]->()-[:TTG_DELTA]->(d)
                WHERE coalesce(d.collection_order,0) <= $head
                RETURN d.id ORDER BY d.sequence,d.ordinal
            """,
                c=collection,
                source=source,
                head=head,
            ).value()
            return [self.store.read(tx, did, as_of=cutoff) for did in ids]

        return self.read(read)

    def vectors(self, texts, models):
        """Reuse immutable sentence vectors during subsequent ABIT rebuilds."""
        keys = [key(FORMAT, t) for t in texts]
        found = self.read(
            lambda tx: {
                r["id"]: r["vec"]
                for r in tx.run(
                    """
            UNWIND $ids AS id MATCH (v:TTGRetrievalVector {id:id}) RETURN id,v.vec AS vec
        """,
                    ids=list(set(keys)),
                )
            }
        )
        missing = {k: t for k, t in zip(keys, texts) if k not in found}
        items = list(missing.items())
        for i in range(0, len(items), 32):
            batch = items[i : i + 32]
            vectors = models.dense([v for _, v in batch])
            if len(vectors) != len(batch):
                raise ValueError("Sentence encoder returned the wrong batch size")
            rows = [
                {"id": k, "vec": [float(x) for x in v]}
                for (k, _), v in zip(batch, vectors)
            ]
            self.write(
                lambda tx, batch_rows: tx.run(
                    """
                UNWIND $rows AS row MERGE (v:TTGRetrievalVector {id:row.id})
                ON CREATE SET v.vec=row.vec
            """,
                    rows=batch_rows,
                ).consume(),
                rows,
            )
            found.update({r["id"]: r["vec"] for r in rows})
        return [found[k] for k in keys]

    def save_block(self, collection, part, version, records):
        block = key(
            FORMAT, collection, part, version, [key(compact(rec)) for rec in records]
        )

        def write(tx):
            b = tx.run(
                """
                MERGE (b:TTGRetrievalBlock {id:$block}) RETURN b.ready AS ready
            """,
                block=block,
            ).single()
            if b["ready"]:
                return
            rows = [
                {
                    "id": key(block, r["id"]),
                    "record_id": r["id"],
                    "payload": compact(r),
                    "kind": r["kind"],
                    "source": r.get("delta_id"),
                }
                for r in records
            ]
            for start in range(0, len(rows), 256):
                tx.run(
                    """
                    MATCH (b:TTGRetrievalBlock {id:$block})
                    UNWIND $rows AS r CREATE (b)-[:TTG_RECORD]->(n:TTGRetrievalRecord)
                    SET n.id=r.id,n.record_id=r.record_id,n.payload=r.payload,n.kind=r.kind
                    WITH n,r WHERE r.kind='episode'
                    MATCH (d:TTGDelta {id:r.source}) CREATE (n)-[:TTG_EPISODE_DELTA]->(d)
                """,
                    block=block,
                    rows=rows[start : start + 256],
                ).consume()
            children = [
                {
                    "parent": key(block, r["id"]),
                    "child": key(block, child),
                    "ordinal": i,
                }
                for r in records
                if r["kind"] == "group"
                for i, child in enumerate(r["children"])
            ]
            if children:
                tx.run(
                    """
                    UNWIND $children AS row
                    MATCH (p:TTGRetrievalRecord {id:row.parent}),(c:TTGRetrievalRecord {id:row.child})
                    SET p:TTGEpisodeGroup CREATE (p)-[:TTG_EPISODE_CHILD {ordinal:row.ordinal}]->(c)
                """,
                    children=children,
                ).consume()
            tx.run(
                "MATCH (b:TTGRetrievalBlock {id:$block}) SET b.ready=true", block=block
            ).consume()

        self.write(write)
        return block

    def records(self, blocks):
        return self.read(
            lambda tx: [
                json.loads(s)
                for s in tx.run(
                    """
            UNWIND $blocks AS id MATCH (:TTGRetrievalBlock {id:id})-[:TTG_RECORD]->(r)
            RETURN r.payload ORDER BY r.id
        """,
                    blocks=blocks,
                ).value()
            ]
        )

    def snapshot(self, collection, revision=None):
        def snapshot(tx):
            if revision is None:
                current = tx.run(
                    "MATCH (s:TTGRetrievalState {id:$c}) RETURN s.current", c=collection
                ).value()
                gen = current[0] if current else None
            else:
                gen = revision
            if not gen:
                return None, []
            row = tx.run(
                """
                MATCH (g:TTGRetrievalGeneration {id:$gen,collection:$c}) RETURN g.manifest
            """,
                gen=gen,
                c=collection,
            ).single()
            if not row:
                raise KeyError("Unknown retrieval revision")
            blocks = [e["block"] for e in json.loads(row[0]).values()]
            return gen, [
                json.loads(p)
                for p in tx.run(
                    """
                UNWIND $blocks AS id MATCH (:TTGRetrievalBlock {id:id})-[:TTG_RECORD]->(r)
                RETURN r.payload ORDER BY r.id
            """,
                    blocks=blocks,
                ).value()
            ]

        return self.read(snapshot)

    def published(self, collection, token):
        return self.read(
            lambda tx: bool(
                tx.run(
                    """
            MATCH (g:TTGRetrievalGeneration {id:$token,collection:$c}) RETURN g.id
        """,
                    c=collection,
                    token=token,
                ).single()
            )
        )

    def publish(self, data, token, manifest):
        def publish(tx):
            row = tx.run(
                """
                MATCH (s:TTGRetrievalState {id:$c}) SET s._lock=true REMOVE s._lock
                WITH s WHERE s.owner=$token AND coalesce(s.current,'')=coalesce($prev,'')
                CREATE (g:TTGRetrievalGeneration {id:$token,collection:$c,watermark:$order,manifest:$manifest})
                CREATE (s)-[:TTG_GENERATION]->(g) SET s.current=$token
                REMOVE s.owner,s.expires,s.last_error
                RETURN g.id
            """,
                c=data["collection"],
                token=token,
                prev=data["revision"],
                order=data["order"],
                manifest=compact(manifest),
            ).single()
            if row:
                tx.run(
                    """
                    MATCH (g:TTGRetrievalGeneration {id:$token}) UNWIND $blocks AS id
                    MATCH (b:TTGRetrievalBlock {id:id}) CREATE (g)-[:TTG_USES_BLOCK]->(b)
                """,
                    token=token,
                    blocks=[part["block"] for part in manifest.values()],
                ).consume()
            return bool(row)

        return self.write(publish)
