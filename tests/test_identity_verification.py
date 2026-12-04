import os
import unittest
from uuid import uuid4

from text_to_graph.graph import Segment
from text_to_graph.identity import Mention, prepare
from text_to_graph.ingestion import ingest_passage
from text_to_graph.store import Store, configured_store
from text_to_graph.verification import verify


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.m = Mention(None, 0, 3, "Ada", "person", True, False, "Ada returned.")
        self.c = {"id": "E", "kind": "person", "keys": ["ada"]}
        self.w = {
            "mention": "prior",
            "entity": "E",
            "delta": "one",
            "source": "s",
            "sequence": 0,
            "ord": 1,
            "start": 2,
            "end": 5,
            "sentence": "Ada came.",
            "surface": "Ada",
        }

    def test_pair_must_beat_null_and_unresolved_competitor(self):
        rival = dict(self.w, mention="another", entity=None)
        for good, bad, ok in [(3, 2, True), (2, 2, False), (-1, -2, False)]:
            proof = verify(
                self.m,
                "E",
                "local coreference",
                [self.c],
                [self.w, rival],
                {"prior"},
                {"prior": good, "another": bad},
                "s",
                "two",
                1,
                "Ada returned.",
            )
            self.assertEqual(proof["verdict"] == "supported", ok)
            self.assertEqual(proof["witness"]["delta"], "one")

    def test_contained_antecedent_requires_a_single_anchor(self):
        old = "The editor Ava arrived."
        offset = len(old) + 1
        pair = ((0, 14), (offset, offset + 3))

        class Prediction:
            reverse_char_map = dict.fromkeys(pair)

            def get_clusters(self, as_strings=False):
                return [list(pair)]

            def get_logit(self, left, right):
                assert (left, right) == pair
                return 5.5

        class Models:
            def prediction(self, text, keep_four=False):
                return Prediction()

        mentions = [{"id": "ava", "start": 11, "end": 14, "kind": "person"}]
        for ambiguous in (False, True):
            if ambiguous:
                mentions.append(
                    {"id": "editor", "start": 4, "end": 10, "kind": "person"}
                )
            result = prepare(
                Segment("s1", 0, 10, "input_limit", None),
                "She spoke.",
                [{"text": old, "mentions": mentions}],
                Models(),
                dense=False,
                span_grounded=True,
                revisable=True,
                verify=True,
            )
            pronoun = next(m for m in result if m.surface == "She")
            if ambiguous:
                self.assertFalse(pronoun.pair_scores)
            else:
                self.assertEqual(pronoun.pair_scores, {"ava": 5.5})
                self.assertEqual(
                    pronoun.pair_alignment["ava"]["antecedent"], "contained"
                )

    def test_cross_source_requires_distinguishing_words(self):
        w = dict(self.w, sentence="Ada restored a brass chronometer.")
        for text, ok in [
            ("Ada returned.", False),
            ("Ada displayed a brass chronometer.", True),
            (w["sentence"], False),
        ]:
            proof = verify(
                self.m,
                "E",
                "distinctive contextual description",
                [self.c],
                [w],
                set(),
                {},
                "other",
                "two",
                0,
                text,
            )
            self.assertEqual(proof["verdict"] == "supported", ok)


@unittest.skipUnless(os.getenv("TTG_TEST_NEO4J") == "1", "requires evaluation database")
class WriterTests(unittest.TestCase):
    def test_retry_unicode_scoped_evidence_and_historical_read(self):
        cfg = configured_store()
        store = Store(cfg.driver, cfg.database)
        store.resolver_version = 5
        col = "eval-v5-test-" + uuid4().hex

        def submit(source, text):
            return ingest_passage(
                store,
                text,
                source,
                0,
                col,
                spans=[(0, len(text))],
                coref=False,
                dense=False,
                parser=lambda t, k, a, b: Segment(k, a, b, "input_limit", None),
            )["delta_ids"][0]

        a = submit("first", "😀 Ada [staff:E2] arrived.")
        b = submit("later", "Ava [staff:E2] left.")
        self.assertEqual(submit("later", "Ava [staff:E2] left."), b)
        with store.session() as session:
            self.assertIsNone(session.execute_read(store.read, b, 1))
            orig = session.execute_read(store.read, a)
            observed = session.execute_read(store.read, b, 2)
        m = next(m for m in observed["mentions"] if m["identifier"] == "E2")
        record = m["decisions"][0]["verification"]
        self.assertEqual(record["scope"], "cross_source")
        self.assertEqual(record["verdict"], "supported")
        w = record["witness"]
        self.assertEqual(w["delta"], a)
        self.assertEqual(orig["text"][w["start"] : w["end"]], "Ada")
