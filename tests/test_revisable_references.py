import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from text_to_graph.graph import Segment, SemanticGraph
from text_to_graph.ingestion import ingest_passage
from text_to_graph.references import event_signature
from text_to_graph.store import Store, configured_store

AMRS = {
    "A cup hit a bowl.": "(h / hit-01 :ARG0 (c / cup) :ARG1 (b / bowl))",
    "Meanwhile.": "(m / meanwhile)",
    "It rolled.": "(r / roll-01 :ARG1 (i / it))",
    "A baker met a sailor.": "(m / meet-03 :ARG0 (a / person :ARG0-of (b / bake-01)) :ARG1 (s / person :ARG0-of (l / sail-01)))",
    "It cracked.": "(c / crack-02 :ARG1 (i / it))",
    "Only the cup cracked.": "(c / crack-02 :ARG1 (x / cup :mod (o / only)))",
    "Only the bowl cracked.": "(c / crack-02 :ARG1 (x / bowl :mod (o / only)))",
    "Correction: only the bowl cracked.": "(r / correct-01 :ARG1 (c / crack-02 :ARG1 (x / bowl :mod (o / only))))",
}


class NoClusters:
    def clusters(self, text):
        return []


class EventSignatureTests(unittest.TestCase):
    def test_literal_verb_evidence_requires_matching_valency(self):
        unary = SemanticGraph.from_penman("(t / train-01 :ARG0 (p / person))", "s1")
        transitive = SemanticGraph.from_penman(
            "(t / train-02 :ARG0 (p / person) :ARG1 (a / animal))", "s1"
        )
        sig = ("train-01", ":ARG0", "s1.t")
        self.assertEqual(event_signature(unary, sig, "She trained.")[-1], "trained")
        self.assertEqual(event_signature(unary, sig, "She exercises.")[-1], "")
        self.assertEqual(
            event_signature(
                transitive, ("train-02", ":ARG0", "s1.t"), "She trained a dog."
            )[-1],
            "",
        )


@unittest.skipUnless(os.getenv("TTG_TEST_NEO4J") == "1", "needs Neo4j")
class RevisionTests(unittest.TestCase):
    def setUp(self):
        config = configured_store()
        self.store = Store(config.driver, config.database)
        self.store.resolver_version = 3
        self.col = "eval-revision-test-" + uuid4().hex

    def submit(self, text, seq, source="story", models=None):
        def parse(raw, ident, a, b):
            return Segment(
                ident, a, b, "ok", SemanticGraph.from_penman(AMRS[raw], ident)
            )

        return ingest_passage(
            self.store,
            text,
            source,
            seq,
            self.col,
            models=models or NoClusters(),
            parser=parse,
            dense=False,
        )["delta_ids"][0]

    def mention(self, did):
        with self.store.session() as s:
            return s.execute_read(self.store.read, did)["mentions"][0]

    def test_source_scope_dispute_correction_and_replay(self):
        self.submit("A cup hit a bowl.", 0)
        original = self.submit("It cracked.", 1)
        self.submit("Only the cup cracked.", 0, "unrelated")
        self.assertEqual(self.mention(original)["resolution"]["state"], "pending")
        self.submit("Only the cup cracked.", 2)
        first = self.mention(original)["resolution"]["entity"]
        self.assertTrue(first)
        self.submit("Only the bowl cracked.", 3)
        m = self.mention(original)
        self.assertEqual(m["resolution"]["state"], "disputed")
        self.assertIsNone(m["resolution"]["entity"])
        self.assertEqual(len(m["decisions"][-1]["claims"]), 2)

        def correct(_):
            return self.submit("Correction: only the bowl cracked.", 4)

        with ThreadPoolExecutor(2) as pool:
            left, right = pool.map(correct, range(2))
        self.assertEqual(left, right)
        m = self.mention(original)
        self.assertEqual(m["resolution"]["state"], "resolved")
        self.assertNotEqual(first, m["resolution"]["entity"])
        self.assertEqual([d["revision"] for d in m["decisions"]], [0, 1, 2, 3])
        self.assertEqual(m["decisions"][-1]["evidence"], left)
        with self.store.session() as s:
            active = s.run(
                "MATCH (:TTGMention {id:$mid})-[:TTG_REFERS_TO]->(e) RETURN e.id",
                mid=m["id"],
            ).value()
        self.assertEqual(active, [m["resolution"]["entity"]])
        from fastapi.testclient import TestClient

        from text_to_graph.server import app

        with TestClient(app) as client:
            response = client.get(f"/v2/deltas/{original}")
            self.assertEqual(response.status_code, 200)
            saved = response.json()["mentions"][0]
        self.assertEqual(saved["resolution"], m["resolution"])
        self.assertEqual(
            {a for o in saved["resolution"]["options"] for a in o["aliases"]},
            {"cup", "bowl"},
        )
        full = (
            "A cup hit a bowl.It cracked.Only the cup cracked."
            "Only the bowl cracked.Correction: only the bowl cracked."
        )
        last = saved["decisions"][-1]
        self.assertEqual(full[last["source_start"] : last["source_end"]], "bowl")
        self.assertEqual(
            full[last["statement_start"] : last["statement_end"]],
            "Correction: only the bowl cracked.",
        )

    def test_superseded_pronoun_only_support_reopens_child(self):
        class LinkedPronouns(NoClusters):
            def clusters(self, text):
                return [
                    [
                        (text.index("It cracked"), text.index("It cracked") + 2),
                        (text.index("It rolled"), text.index("It rolled") + 2),
                    ]
                ]

        self.submit("A cup hit a bowl.", 0)
        self.submit("It cracked.", 1)
        self.submit("Only the cup cracked.", 2)
        for sequence in range(3, 7):
            self.submit("Meanwhile.", sequence)
        child = self.submit("It rolled.", 7, models=LinkedPronouns())
        self.assertEqual(self.mention(child)["resolution"]["state"], "resolved")
        self.submit("Correction: only the bowl cracked.", 8)
        m = self.mention(child)
        self.assertEqual(m["resolution"]["state"], "pending")
        self.assertEqual(m["decisions"][-1]["reason"], "antecedent revised")

    def test_distinct_indefinite_participants_override_a_model_merge(self):
        class SamePerson(NoClusters):
            def clusters(self, text):
                return [[(2, 7), (14, 20)]]

        did = self.submit("A baker met a sailor.", 0, models=SamePerson())
        with self.store.session() as session:
            mentions = session.execute_read(self.store.read, did)["mentions"]
        self.assertEqual([m["surface"] for m in mentions], ["baker", "sailor"])
        self.assertEqual(
            [m["decisions"][0]["action"] for m in mentions], ["create", "create"]
        )
        self.assertNotEqual(
            mentions[0]["decisions"][0]["entity"], mentions[1]["decisions"][0]["entity"]
        )

    def test_two_indistinguishable_events_remain_open(self):
        self.submit("A cup hit a bowl.", 0)
        refs = [self.submit("It cracked.", i) for i in (1, 2)]
        self.submit("Only the bowl cracked.", 3)
        self.assertEqual(
            [self.mention(i)["resolution"]["state"] for i in refs],
            ["pending", "pending"],
        )
