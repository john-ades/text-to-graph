import os
import unittest
from copy import copy
from unittest.mock import Mock
from uuid import uuid4

from text_to_graph.graph import Segment, SemanticGraph
from text_to_graph.identity import NAME_ONLY_REASON, choose, prepare
from text_to_graph.ingestion import ingest_passage
from text_to_graph.store import configured_store


def parse_john(_raw, ident, a, b):
    graph = SemanticGraph.from_penman(
        '(p / person :name (n / name :op1 "John"))', ident
    )
    return Segment(ident, a, b, "ok", graph)


class NamesakeChoice(unittest.TestCase):
    def test_a_standalone_name_cannot_be_linked_by_rank_or_suggested_antecedent(self):
        text = "“John!”"
        (mention,) = prepare(
            parse_john(text, "s1", 0, len(text)),
            text,
            [],
            None,
            coref=False,
            dense=False,
        )
        candidates = [
            {"id": eid, "kind": "person", "keys": [name], "description": name}
            for eid, name in (("a", "john"), ("b", "john smith"))
        ]
        rank = Mock(return_value="b")
        for pool, anchored in [
            (candidates[:1], set()),
            (candidates, set()),
            (candidates, {"a"}),
            (candidates[1:], set()),
            ([{**candidates[0], "kind": "company"}], set()),
        ]:
            with self.subTest(pool=pool, anchored=anchored):
                self.assertEqual(
                    choose(mention, pool, anchored, rank),
                    ("defer", None, NAME_ONLY_REASON),
                )
        rank.assert_not_called()
        self.assertEqual(choose(mention, [], set())[0], "create")

    def test_reranking_a_first_name_in_an_uninformative_sentence_is_insufficient(self):
        text = "John arrived."
        (mention,) = prepare(
            parse_john(text, "s1", 0, len(text)),
            text,
            [],
            None,
            coref=False,
            dense=False,
        )
        pool = [
            {"id": eid, "kind": "person", "keys": ["john"], "description": desc}
            for eid, desc in (
                ("a", "John repairs boats."),
                ("b", "John repairs clocks."),
            )
        ]
        rank = Mock(return_value="b")
        self.assertEqual(choose(mention, pool, set(), rank)[0], "defer")
        rank.assert_not_called()

    def test_shared_function_words_do_not_disambiguate_a_name(self):
        text = "After lunch John signed for a delivery."
        (mention,) = prepare(
            parse_john(text, "s1", 0, len(text)),
            text,
            [],
            None,
            coref=False,
            dense=False,
        )
        candidate = {
            "id": "a",
            "kind": "person",
            "keys": ["john"],
            "cosine": 0.99,
            "description": "John (person). After class John waited for Nina.",
        }
        self.assertEqual(choose(mention, [candidate], set())[0], "defer")


@unittest.skipUnless(os.environ.get("TTG_TEST_NEO4J") == "1", "needs isolated Neo4j")
class NamesakePersistence(unittest.TestCase):
    def test_two_distinct_named_entities_and_independent_documents(self):
        for version in (1, 5):
            with self.subTest(resolver=version):
                store = copy(configured_store())
                store.resolver_version = version
                store.v5_policy = "alternatives" if version == 5 else "baseline"
                store.ready = False
                col = "eval-name-only-" + uuid4().hex

                def observe(raw, source, rank=None, *, store=store, col=col):
                    receipt = ingest_passage(
                        store,
                        raw,
                        source,
                        collection=col,
                        parser=parse_john,
                        coref=False,
                        dense=False,
                        rerank=rank,
                    )
                    with store.session() as session:
                        delta = session.execute_read(
                            store.read, receipt["delta_ids"][0]
                        )
                    return next(
                        m
                        for m in delta["mentions"]
                        if m["surface"] == "John" and m.get("node")
                    )

                first = observe("John [staff:A] repaired a boat.", "boatyard")[
                    "decisions"
                ][-1]["entity"]
                one = observe("John", "third-party-note")
                self.assertIsNone(one["decisions"][-1].get("entity"))
                second = observe("John [staff:B] repaired a clock.", "clockmaker")[
                    "decisions"
                ][-1]["entity"]
                self.assertTrue(first and second and first != second)
                rank = Mock(return_value=second)
                bare = observe("John.", "another-note", rank)
                decision = bare["decisions"][-1]
                self.assertEqual(decision["reason"], NAME_ONLY_REASON)
                self.assertEqual(decision["action"], "defer")
                self.assertTrue({first, second}.issubset(decision["candidates"]))
                rank.assert_not_called()
                self.assertEqual(
                    observe("John [staff:B] returned.", "signed-note")["decisions"][-1][
                        "entity"
                    ],
                    second,
                )
                with store.session() as session:
                    session.execute_write(
                        store.revise, [bare["id"]], second, "model-only", "person"
                    )
                    links = session.run(
                        "MATCH (:TTGMention {id:$m})-[r:TTG_REFERS_TO]->() RETURN count(r) AS n",
                        m=bare["id"],
                    ).single()["n"]
                    self.assertEqual(links, 0)
                    # A pending observation written by an older version only has
                    # its source text, AMR name role and original decision.
                    session.run(
                        """MATCH (m:TTGMention {id:$m})-[:TTG_DECISION]->(d)
                           REMOVE m.standalone_name SET d.reason='insufficient distinguishing evidence'""",
                        m=bare["id"],
                    ).consume()
                    session.execute_write(
                        store.revise, [bare["id"]], second, "model-only", "person"
                    )
                    legacy_links = session.run(
                        "MATCH (:TTGMention {id:$m})-[r:TTG_REFERS_TO]->() RETURN count(r) AS n",
                        m=bare["id"],
                    ).single()["n"]
                    self.assertEqual(legacy_links, 0)
