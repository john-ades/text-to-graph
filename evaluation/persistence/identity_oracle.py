"""Development-only candidate injection using exact, previously grounded gold mentions."""

from collections import defaultdict

from text_to_graph.identity import cosine
from text_to_graph.store import Store, key


class CandidateOracle(Store):
    def set_prefix(self, col, doc, seq):
        self.gold = {tuple(x[:2]): x[2] for x in doc["sentences"][seq]["mentions"]}
        self.priors = defaultdict(list)
        for i, sentence in enumerate(doc["sentences"][: seq + 1]):
            did = key(key(key(col, doc["doc"]), i), 0)
            for a, b, chain in sentence["mentions"]:
                self.priors[chain].append((key(did, a, b), b if i == seq else -1))

    def candidates(self, tx, collection, m, anchors, nearby):
        pool = super().candidates(tx, collection, m, anchors, nearby)
        chain = self.gold.get((m.start, m.end))
        if chain is None:
            return pool
        rows = tx.run(
            """
            UNWIND $mids AS mid MATCH (m:TTGMention {id:mid})
            OPTIONAL MATCH (m)-[:TTG_HEAD_MENTION]->(h)
            WITH coalesce(h,m) AS m MATCH (m)-[:TTG_REFERS_TO]->(e:TTGEntity {collection:$col})
            RETURN DISTINCT e{.id,.kind,.keys,.description,.namespace,.identifier,.embedding,.first_delta,.latest_delta} AS entity
            """,
            mids=[mid for mid, end in self.priors[chain] if end <= m.start],
            col=collection,
        ).value()
        seen = {c["id"] for c in pool}
        for c in rows:
            if c["id"] not in seen:
                c["cosine"] = cosine(m.query, c.pop("embedding"))
                pool.append(c)
        return pool
