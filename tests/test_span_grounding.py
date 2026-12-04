import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from unittest.mock import patch
from uuid import uuid4

from text_to_graph.graph import Segment, SemanticGraph
from text_to_graph.identity import prepare
from text_to_graph.ingestion import ingest_passage
from text_to_graph.store import Store, configured_store, key


def missing(raw, ident, start, end):
    return Segment(ident, start, end, "backoff", detail="test parser")


class Clusters:
    def clusters(self, text):
        return []


@unittest.skipUnless(find_spec("en_core_web_sm"), "requires grounding extra")
class GroundingTests(unittest.TestCase):
    def test_repeated_unicode_mentions_without_amr(self):
        text = "😀 Renée said she saw her in her old house."
        mentions = prepare(
            missing(text, "s1", 0, len(text)),
            text,
            [],
            Clusters(),
            span_grounded=True,
            revisable=True,
            dense=False,
        )
        self.assertEqual(
            [(m.start, m.end) for m in mentions if m.surface == "her"],
            [
                (text.index("her"), text.index("her") + 3),
                (text.rindex("her"), text.rindex("her") + 3),
            ],
        )
        self.assertTrue(
            all(m.surface == text[m.start : m.end] and m.node is None for m in mentions)
        )
        self.assertIn("her old house", {m.surface for m in mentions})
        phrase = next(m for m in mentions if m.surface == "her old house")
        self.assertEqual(text[slice(*phrase.head)], "house")

    def test_proposed_cluster_is_causal_and_splits_nested_mentions(self):
        class Ordered:
            def clusters(self, text):
                return [[(0, 3), (8, 13)]]

        text = "She saw Alice."
        mentions = prepare(
            missing(text, "s1", 0, len(text)),
            text,
            [],
            Ordered(),
            span_grounded=True,
            revisable=True,
            dense=False,
        )
        self.assertEqual(mentions[0].antecedents, [])
        alice = next(m for m in mentions if m.surface == "Alice")
        self.assertEqual(alice.antecedents, [mentions[0].anchor])

    def test_native_reentrancy_uses_edge_ordinal(self):
        text = "He said he smiled."
        graph = SemanticGraph.from_penman(
            "(s / say-01 :ARG0 (h / he) :ARG1 (m / smile-01 :ARG0 h))", "s1"
        )
        rows = prepare(
            Segment("s1", 0, len(text), "ok", graph),
            text,
            [],
            None,
            coref=False,
            dense=False,
            span_grounded=True,
        )
        pronouns = [m for m in rows if m.pronoun]
        self.assertEqual(
            [(m.node, m.roles) for m in pronouns], [("s1.h", [0]), ("s1.h", [2])]
        )


@unittest.skipUnless(
    find_spec("en_core_web_sm") and os.getenv("TTG_TEST_NEO4J") == "1",
    "requires grounding extra and Neo4j",
)
class GroundingPersistenceTests(unittest.TestCase):
    def setUp(self):
        cfg = configured_store()
        self.store = Store(cfg.driver, cfg.database)
        self.store.resolver_version = 4
        self.collection = "eval-span-" + uuid4().hex

    def submit(self, text, seq=0, parser=missing):
        return ingest_passage(
            self.store,
            text,
            "doc",
            seq,
            self.collection,
            parser=parser,
            models=Clusters(),
            dense=False,
            spans=[(0, len(text))],
        )["delta_ids"][0]

    def read(self, did, cutoff=None):
        with self.store.session() as sess:
            return sess.execute_read(self.store.read, did, cutoff)

    def test_null_alignment_atomic_retry_and_http_cutoff(self):
        text = "😀 Renée [staff:E2] waved her hand."
        original = self.store.resolve_mentions

        def interrupt(*args):
            original(*args)
            raise RuntimeError("interrupt")

        with (
            patch.object(self.store, "resolve_mentions", side_effect=interrupt),
            self.assertRaisesRegex(RuntimeError, "interrupt"),
        ):
            self.submit(text)
        with ThreadPoolExecutor(2) as pool:
            a, b = pool.map(lambda _: self.submit(text), range(2))
        self.assertEqual(a, b)
        result = self.read(a)
        self.assertIsNone(result["segment"]["graph"])
        for mention in result["mentions"]:
            self.assertEqual(mention["id"], key(a, mention["start"], mention["end"]))
            self.assertEqual(mention["alignments"], [])
        self.assertIsNone(self.read(a, 0))
        self.assertEqual(result, self.read(a, 1))
        from fastapi.testclient import TestClient

        from text_to_graph.server import app

        with TestClient(app) as c:
            url = "/v2/deltas/" + a
            self.assertEqual(c.get(url, params={"as_of": 0}).status_code, 404)
            self.assertEqual(c.get(url, params={"as_of": -1}).status_code, 422)
            self.assertTrue(c.get(url, params={"as_of": 1}).json()["mentions"])

    def test_later_alias_does_not_leak_into_older_options(self):
        self.submit("Groß [staff:E1] met Ada [staff:E2].")
        pronoun = self.submit("She waved.", 1)
        before = self.read(pronoun, 2)
        aliases = {
            name
            for item in before["mentions"]
            if item["surface"] == "She"
            for opt in item["resolution"]["options"]
            for name in opt["aliases"]
        }
        self.assertIn("gross", aliases)
        self.submit("Alicia [staff:E1] arrived.", 2)
        current = self.read(pronoun)
        self.assertEqual(self.read(pronoun, 2), before)
        opts = next(m for m in current["mentions"] if m["surface"] == "She")[
            "resolution"
        ]["options"]
        self.assertIn("alicia", {a for o in opts for a in o["aliases"]})

    def test_weather_pronoun_remains_observed(self):
        did = self.submit("It snowed.")
        m = self.read(did)["mentions"][0]
        self.assertTrue(m["nonreferential"])
        self.assertIsNone(m["decisions"][0].get("entity"))


@unittest.skipUnless(
    find_spec("en_core_web_sm") and os.getenv("TTG_TEST_NEO4J") == "1",
    "requires grounding extra and Neo4j",
)
class ScopedEvidenceTests(unittest.TestCase):
    def test_attributed_claim_keeps_speaker_and_polarity(self):
        text = 'Mira said, "Only the cup did not crack."'
        cfg = configured_store()
        store = Store(cfg.driver, cfg.database)
        store.resolver_version = 4
        receipt = ingest_passage(
            store,
            text,
            "witness",
            0,
            "eval-attribution-" + uuid4().hex,
            parser=missing,
            coref=False,
            dense=False,
            spans=[(0, len(text))],
        )
        with store.session() as s:
            d = s.execute_read(store.read, receipt["delta_ids"][0])
        (claim,) = d["claims"]
        self.assertEqual(claim["scope"], "reported")
        self.assertEqual(text[claim["speaker_start"] : claim["speaker_end"]], "Mira")
        self.assertEqual(claim["polarity"], "negative")
        self.assertIn("cup", text[claim["start"] : claim["end"]])

    def test_v4_scoped_identifier_across_sources(self):
        cfg = configured_store()
        store = Store(cfg.driver, cfg.database)
        store.resolver_version = 4
        col = "eval-scoped-" + uuid4().hex
        ids = []
        for i, text in enumerate(
            [
                "Ada [staff:E2] arrived.",
                "Ava [staff:E2] left.",
                "Ava [guest:E2] arrived.",
            ]
        ):
            did = ingest_passage(
                store,
                text,
                str(i),
                0,
                col,
                parser=missing,
                coref=False,
                dense=False,
                spans=[(0, len(text))],
            )["delta_ids"][0]
            with store.session() as s:
                data = s.execute_read(store.read, did)
            mention = next(m for m in data["mentions"] if m["identifier"] == "E2")
            ids.append(mention["decisions"][0]["entity"])
        self.assertEqual(ids[0], ids[1])
        self.assertNotEqual(ids[1], ids[2])
