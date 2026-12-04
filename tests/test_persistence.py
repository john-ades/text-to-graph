import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from text_to_graph.graph import Segment, SemanticGraph
from text_to_graph.identity import Mention, aligned_mentions, choose
from text_to_graph.ingestion import ingest_passage
from text_to_graph.store import SequenceConflict, configured_store, key


def parse(raw, ident, a, b):
    return Segment(ident, a, b, "ok", SemanticGraph.from_penman("(r / report)", ident))


class IdentityTests(unittest.TestCase):
    def test_trusted_id_conflict_even_with_coreference(self):
        m = Mention("s1.a", 0, 4, "Mira", "person", True, True, "Mira", "staff", "E2")
        c = dict(
            id="1",
            kind="person",
            keys=["mira"],
            namespace="staff",
            identifier="E1",
            description="Mira",
        )
        self.assertEqual(choose(m, [c], {"1"})[0], "create")

    def test_alignment_uses_unicode_spans_and_skips_repeated_name(self):
        graph = SemanticGraph.from_penman(
            '(m / person :name (n / name :op1 "Renée"))', "s1"
        )
        for text, expected in [
            ("😀 Renée [staff:E2] filed it.", [(2, 7, "staff", "E2")]),
            ("Renée saw Renée.", []),
        ]:
            seg = Segment("s1", 0, len(text), "ok", graph)
            self.assertEqual(
                [
                    (m.start, m.end, m.namespace, m.identifier)
                    for m in aligned_mentions(seg, text)
                ],
                expected,
            )


@unittest.skipUnless(
    os.getenv("TTG_TEST_NEO4J") == "1",
    "enable tests against a local Neo4j evaluation collection",
)
class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.store = configured_store()
        self.col = "eval-" + uuid4().hex

    def ingest(self, text, seq=0, parser=parse, source="doc"):
        return ingest_passage(
            self.store,
            text,
            source,
            seq,
            self.col,
            parser=parser,
            coref=False,
            dense=False,
        )

    def read(self, id):
        with self.store.session() as s:
            return s.execute_read(self.store.read, id)

    def test_archive(self):
        root = Path(__file__).resolve().parents[1] / "evaluation" / "specialists"
        corpus = {r["id"]: r for r in json.loads((root / "corpus.json").read_text())}
        count = 0
        for row in map(json.loads, (root / "amr.jsonl").read_text().splitlines()):
            doc = corpus[row["id"]]
            if doc["lang"] != "en":
                continue
            pos = 0
            spans = []
            for text in doc["segments"]:
                start = doc["text"].index(text, pos)
                pos = start + len(text)
                spans.append((start, pos))
            graphs = row["graph"].split("\n\n")

            def archived(raw, ident, a, b):
                i = int(ident[1:]) - 1
                return Segment(
                    ident,
                    a,
                    b,
                    {"OK": "ok", "FIXED": "repaired"}[row["segments"][i]],
                    SemanticGraph.from_penman(graphs[i], ident),
                )

            result = ingest_passage(
                self.store,
                doc["text"],
                doc["id"],
                0,
                self.col,
                parser=archived,
                coref=False,
                dense=False,
                spans=spans,
            )
            for i, did in enumerate(result["delta_ids"]):
                d = self.read(did)
                self.assertEqual(d["text"], doc["segments"][i])
                self.assertEqual(
                    d["segment"], asdict(archived(d["text"], f"s{i + 1}", *spans[i]))
                )
                count += 1
        self.assertEqual(count, 121)

    def test_partial_replay_and_concurrent_callers(self):
        def fail(raw, ident, a, b):
            if ident == "s2":
                raise RuntimeError("interrupted")
            return parse(raw, ident, a, b)

        text = "A report arrived. A report vanished."
        with self.assertRaises(RuntimeError):
            self.ingest(text, parser=fail)
        with self.assertRaises(SequenceConflict):
            self.ingest("Different.")
        with self.assertRaises(SequenceConflict):
            self.ingest("Later.", 1)
        with ThreadPoolExecutor(3) as pool:
            receipts = list(pool.map(lambda _: self.ingest(text), range(3)))
        self.assertEqual(receipts, [receipts[0]] * 3)
        self.assertEqual(len(receipts[0]["delta_ids"]), 2)
        self.assertEqual(self.ingest(text), receipts[0])
        self.assertNotEqual(self.ingest(text, source="other"), receipts[0])
        d = self.read(self.ingest(" 😀 report.", 1)["delta_ids"][0])
        self.assertEqual(d["segment"]["start"], len(text) + 1)
        self.assertEqual(d["text"], "😀 report.")

    def test_rollback_inside_delta(self):
        with patch.object(self.store, "candidates", side_effect=RuntimeError("abort")):
            with self.assertRaises(RuntimeError):
                self.ingest("A report arrived.")
        did = key(key(key(self.col, "doc"), 0), 0)
        self.assertIsNone(self.read(did))
        self.assertEqual(self.ingest("A report arrived.")["delta_ids"], [did])

    def test_isolation_and_missing_graph(self):
        def named(raw, ident, a, b):
            return Segment(
                ident,
                a,
                b,
                "ok",
                SemanticGraph.from_penman(
                    '(p / person :name (n / name :op1 "Mira"))', ident
                ),
            )

        def initial():
            return self.read(
                self.ingest("Mira [staff:E7] arrived.", parser=named)["delta_ids"][0]
            )["mentions"][0]["decisions"][0]

        a = initial()
        self.col += "-independent"
        b = initial()
        self.assertEqual([a["action"], b["action"]], ["create", "create"])
        self.assertNotEqual(a["entity"], b["entity"])
        d = self.read(
            self.ingest(
                "Too long.",
                1,
                lambda _, i, a, b: Segment(i, a, b, "input_limit", detail="limit"),
            )["delta_ids"][0]
        )
        self.assertIsNone(d["segment"]["graph"])
        self.assertEqual(d["segment"]["status"], "input_limit")

    def test_later_grounded_antecedent_revises_deferred_mention(self):
        class Chain:
            def clusters(self, text):
                if "Mira" in text:
                    a = text.index("Mira")
                    return [[(0, 3), (a, a + 4)]]
                return []

        def parser(raw, ident, a, b):
            g = (
                "(s / she)"
                if "She" in raw
                else '(p / person :name (n / name :op1 "Mira"))'
            )
            return Segment(ident, a, b, "ok", SemanticGraph.from_penman(g, ident))

        def submit(t, i):
            return ingest_passage(
                self.store,
                t,
                "doc",
                i,
                self.col,
                models=Chain(),
                parser=parser,
                dense=False,
            )["delta_ids"][0]

        first = submit("She arrived.", 0)
        self.assertEqual(
            self.read(first)["mentions"][0]["decisions"][0]["action"], "defer"
        )
        later = submit("Her name was Mira [staff:E7].", 1)
        decisions = self.read(first)["mentions"][0]["decisions"]
        self.assertEqual([d["action"] for d in decisions], ["defer", "link"])
        self.assertEqual(decisions[-1]["evidence"], later)
        self.assertEqual(
            decisions[-1]["entity"],
            self.read(later)["mentions"][0]["decisions"][0]["entity"],
        )

    def test_http_contract_and_replay(self):
        import asyncio
        import httpx
        from text_to_graph.server import app

        async def check():
            with patch(
                "text_to_graph.ingestion.ingest",
                side_effect=lambda text, source_id, sequence, collection: self.ingest(
                    text, sequence, source=source_id
                ),
            ):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client:
                    payload = dict(
                        text="A report arrived.", source_id="api", collection=self.col
                    )
                    first = await client.post("/v2/ingest", json=payload)
                    self.assertEqual(first.status_code, 200)
                    read = await client.get(
                        "/v2/deltas/" + first.json()["delta_ids"][0]
                    )
                    self.assertEqual(read.json()["text"], payload["text"])
                    conflict = await client.post(
                        "/v2/ingest", json=dict(payload, sequence=4)
                    )
                    self.assertEqual(conflict.status_code, 409)
                    self.assertEqual(conflict.json()["detail"]["expected_sequence"], 1)
                    missing = await client.get("/v2/deltas/missing")
                    self.assertEqual(missing.status_code, 404)

        asyncio.run(check())

    def test_concurrent_sources_share_one_scoped_entity(self):
        def parse_asset(raw, ident, a, b):
            graph = SemanticGraph.from_penman(
                '(p / pump :name (n / name :op1 "P-17"))', ident
            )
            return Segment(ident, a, b, "ok", graph)

        def asset(source, text):
            delta = self.ingest(text, source=source, parser=parse_asset)["delta_ids"][0]
            return self.read(delta)["mentions"][0]["decisions"][0]

        with ThreadPoolExecutor(2) as pool:
            north = list(
                pool.map(
                    lambda s: asset(s, "North Mill’s feed pump P-17 stopped."),
                    ["n1", "n2"],
                )
            )
        self.assertCountEqual([x["action"] for x in north], ["link", "create"])
        self.assertEqual(north[0]["entity"], north[1]["entity"])
        south = asset("s1", "South Mill’s feed pump P-17 stopped.")
        self.assertNotEqual(north[0]["entity"], south["entity"])
        ambiguous = asset("unknown", "P-17 stopped.")
        self.assertEqual(ambiguous["action"], "defer")
        self.assertEqual(
            set(ambiguous["candidates"]), {north[0]["entity"], south["entity"]}
        )

    def test_whitespace_submission_and_sequence_offsets(self):
        self.assertEqual(self.ingest("  \n")["delta_ids"], [])
        self.assertEqual(self.ingest("  \n")["delta_ids"], [])
        record = self.read(self.ingest("A report arrived.", 1)["delta_ids"][0])
        self.assertEqual(record["segment"]["start"], 3)
        mention = record["mentions"][0]
        self.assertEqual(mention["source_start"], 3 + mention["start"])

    def test_late_scoped_id_preserves_known_canonical_node(self):
        class Chain:
            def clusters(self, text):
                first, last = text.find("Mira"), text.rfind("Mira")
                return [[(first, first + 4), (last, last + 4)]] if first != last else []

        def named(raw, ident, a, b):
            return Segment(
                ident,
                a,
                b,
                "ok",
                SemanticGraph.from_penman(
                    '(p / person :name (n / name :op1 "Mira"))', ident
                ),
            )

        evidence = []
        for i, t in enumerate(["Mira arrived.", "Mira [staff:17] signed."]):
            rec = ingest_passage(
                self.store,
                t,
                "doc",
                i,
                self.col,
                parser=named,
                models=Chain(),
                dense=False,
            )
            evidence.append(self.read(rec["delta_ids"][0]))
        eid = evidence[0]["mentions"][0]["decisions"][0]["entity"]
        later = evidence[1]["mentions"][0]
        self.assertEqual(later["decisions"][0]["entity"], eid)
        external = self.read(
            self.ingest("Mira [staff:17] left.", source="another", parser=named)[
                "delta_ids"
            ][0]
        )
        self.assertEqual(external["mentions"][0]["decisions"][0]["entity"], eid)
        self.assertEqual(
            external["mentions"][0]["decisions"][0]["reason"], "scoped identifier"
        )
        self.assertLess(
            evidence[0]["collection_order"], evidence[1]["collection_order"]
        )
