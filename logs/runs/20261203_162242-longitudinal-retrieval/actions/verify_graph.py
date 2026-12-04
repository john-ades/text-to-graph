"""Read the final Neo4j relationships after all documents have been committed."""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "evaluation/retrieval")
from longitudinal import find_mention, read_delta

from text_to_graph.store import configured_store

root = Path(__file__).resolve().parents[1]
store = configured_store()


def read(path):
    return json.loads(path.read_text())


def links(session, mid):
    return [
        r["id"]
        for r in session.run(
            """MATCH (:TTGMention {id:$m})-[:TTG_REFERS_TO]->(e:TTGEntity)
               RETURN e.id AS id ORDER BY id""",
            m=mid,
        )
    ]


def verify(work):
    rows = read(work / "durable.json")
    cohort = read(work / "cohort.json")
    assert len(rows) == len(cohort["cases"])
    actual = []
    with store.session() as session:
        for row in rows:
            delta = read_delta(store, row["delta"])
            mention, method = find_mention(delta, row)
            if mention is None:
                assert row["writer"]["action"] == "unobserved"
                continue
            eids = links(session, mention["id"])
            saved = row["writer"]["entity"]
            assert eids == ([saved] if saved else []), (row["text"], eids, saved)
            actual.append(
                {
                    "source": delta["source_id"],
                    "label": row["identity"],
                    "text": row["text"],
                    "alignment": method,
                    "mention": mention["id"],
                    "action": row["writer"]["action"],
                    "entity_edges": eids,
                }
            )
        anchors = read(work / "anchors.json")
        johns = [a for a in anchors if a["identity"] in {"john-clock", "john-sail"}]
        assert len(johns) == 2 and len({a["entity"] for a in johns}) == 2
        assert next(r for r in actual if r["text"] == "John")["entity_edges"] == []
        for john in johns:
            contextual = next(r for r in actual if r["label"] == john["identity"])
            assert contextual["entity_edges"] == [john["entity"]]
        scoped = [
            session.run(
                "MATCH (e:TTGEntity {id:$id}) RETURN e.namespace AS namespace,e.identifier AS identifier,e.id AS entity",
                id=a["entity"],
            )
            .single()
            .data()
            for a in johns
        ]
        assert {(e["namespace"], e["identifier"]) for e in scoped} == {
            ("staff", "J1"),
            ("staff", "J2"),
        }
        solo = read(work / "one-john.json")
        incoming = read_delta(store, solo["probe_delta"])
        primary, _ = find_mention(
            incoming, next(c for c in cohort["cases"] if c["text"] == "John")
        )
        assert primary is not None
        assert not links(session, primary["id"])
    return {
        "commits": len(rows),
        "aligned": len(actual),
        "actions": dict(Counter(r["action"] for r in actual)),
        "john_entities": scoped,
        "sole_known_john_probe_edges": [],
        "observations": actual,
    }


out = {
    stage: verify(work)
    for stage, work in (
        ("primary", root / "working"),
        ("replay", root / "working/replay"),
        ("verified", root / "working/verified"),
    )
}
(root / "reports/final-graph.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False) + "\n"
)
