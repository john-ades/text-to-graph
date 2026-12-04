"""Restore exactly one earlier link on a diagnostic stream, then replay the normal writer."""

from text_to_graph.store import Store


class RestoreDecision(Store):
    def __init__(self, driver, database, spec):
        super().__init__(driver, database)
        self.spec = spec
        self.applied = False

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
        target, source = self.spec["target"], self.spec["antecedent"]
        if (sequence, m.start, m.end) == tuple(target):
            row = tx.run(
                """
                MATCH (:TTGSource {id:$sid,name:$doc})
                MATCH (d:TTGDelta {source:$sid,sequence:$seq,ordinal:0})-[:TTG_MENTION]->(m:TTGMention {start:$start,end:$end})-[:TTG_REFERS_TO]->(e)
                RETURN e.id AS eid,d.id AS delta,m.id AS mention,d.start AS base
                """,
                sid=sid,
                doc=self.spec["doc"],
                seq=source[0],
                start=source[1],
                end=source[2],
            ).single()
            if row:
                self.applied = True
                reason = "diagnostic restoration of one source-grounded decision"
                return (
                    "link",
                    row["eid"],
                    reason,
                    {
                        "verdict": "supported",
                        "reason": reason,
                        "proposed_entity": row["eid"],
                        "witness": {
                            "source": sid,
                            "delta": row["delta"],
                            "mention": row["mention"],
                            "start": row["base"] + source[1],
                            "end": row["base"] + source[2],
                        },
                    },
                )
        return super().review_proposal(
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
        )
