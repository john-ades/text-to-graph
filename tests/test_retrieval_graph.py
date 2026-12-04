"""Role-preserving retrieval contracts, with a deterministic search/scoring fixture."""

import unittest
from dataclasses import asdict

from text_to_graph.graph import SemanticGraph
from text_to_graph.retrieval_graph import project_delta
from text_to_graph.retrieval_search import search_memory_impl


def sentence(sid, text, notation, *, names=None, collection="lab", start=0):
    graph = asdict(SemanticGraph.from_penman(notation, "s1")) if notation else None
    return {
        "delta_id": sid,
        "source_id": "manual",
        "collection": collection,
        "collection_order": 3,
        "text": text,
        "segment": {
            "id": "s1",
            "start": start,
            "end": start + len(text),
            "status": "ok" if graph else "backoff",
            "graph": graph,
        },
        "mentions": [
            {"node": "s1." + node, "surface": surface, "decisions": [decision]}
            for node, (surface, decision) in (names or {}).items()
        ],
    }


JO = {"action": "link", "entity": "Jo-entity"}
QUERY = '(t / thank-01 :ARG0 (m / person :name (n / name :op1 "Mira")) :ARG1 (j / person :ARG0-of (e / engineer-01) :ARG0-of (r / repair-01 :ARG1 (p / pump :name (pn / name :op1 "P-17")))))'
THANK = '(t / thank-01 :ARG0 (m / person :name (n / name :op1 "Mira")) :ARG1 (j / person :name (jn / name :op1 "Jo")))'
REPAIR = '(r / repair-01 :ARG0 (j / person :name (jn / name :op1 "Jo") :ARG0-of (e / engineer-01)) :ARG1 (p / pump :name (n / name :op1 "P-17")))'
PLAN = '(p / plan-01 :ARG0 (j / person :name (jn / name :op1 "Jo") :ARG0-of (e / engineer-01)) :ARG1 (r / repair-01 :ARG0 j :ARG1 (x / pump :name (n / name :op1 "P-17"))))'


class GraphRetrieval(unittest.TestCase):
    @staticmethod
    def run_search(
        deltas,
        query=QUERY,
        seed_ids=None,
        *,
        extra_records=(),
        kinds=None,
        scoring=None,
        segments=None,
        index_override=None,
    ):
        records = [record for delta in deltas for record in project_delta(delta)]
        records.extend(extra_records)

        class Repository:
            def snapshot(self, collection):
                return "snapshot", records

        class Index:
            def search(self, collection, revision, query, models, *, limit, kinds=None):
                ids = seed_ids if seed_ids is not None else [r["id"] for r in records]
                return {
                    ch: [(i, 1.0) for i in ids] for ch in ("sparse", "dense", "colbert")
                }

        class Models:
            def rerank(self, text, documents):
                return scoring(text, documents) if scoring else [0.0] * len(documents)

        item = sentence("q", "Query", query)
        return search_memory_impl(
            "Query",
            "lab",
            100,
            repository=Repository(),
            index=index_override or Index(),
            models=Models(),
            kinds=kinds,
            parser=lambda text: {"segments": segments or [item["segment"]]},
        )

    def test_two_hop_requires_active_binding_and_preserves_source(self):
        d1 = sentence("a", "Mira thanked Jo.", THANK, names={"j": ("Jo", JO)})
        d2 = sentence(
            "b", "Jo repaired P-17.", REPAIR, names={"j": ("Jo", JO)}, start=28
        )
        answer = self.run_search([d1, d2], seed_ids=["a"])
        paths = [
            r
            for r in answer["results"]
            if r["kind"] == "path" and r["path_type"] == "facts"
        ]
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0]["match_status"], "supported")
        self.assertEqual(paths[0]["bindings"]["s1.j"]["entity_id"], "Jo-entity")
        self.assertEqual([e["delta_id"] for e in paths[0]["evidence"]], ["a", "b"])
        self.assertEqual(paths[0]["evidence"][1]["start"], 28)
        self.assertEqual(
            [f["predicate"] for f in paths[0]["facts"]], ["thank-01", "repair-01"]
        )
        for decision in [
            {"action": "link", "entity": "other"},
            {"state": "disputed", "entity": None},
        ]:
            with self.subTest(decision=decision):
                d2["mentions"][0]["decisions"] = [decision]
                self.assertFalse(
                    [
                        r
                        for r in self.run_search([d1, d2])["results"]
                        if r.get("path_type") == "facts"
                    ]
                )

    def test_intention_and_reversed_roles(self):
        d1 = sentence("a", "Mira thanked Jo.", THANK, names={"j": ("Jo", JO)})
        d2 = sentence("b", "Jo plans to repair P-17.", PLAN, names={"j": ("Jo", JO)})
        answer = self.run_search([d1, d2])
        path = next(
            r
            for r in answer["results"]
            if r["kind"] == "path" and r["path_type"] == "facts"
        )
        self.assertEqual(path["match_status"], "partial")
        self.assertTrue(any("scope" in field for field in path["missing"]))
        flipped = (
            THANK.replace('"Mira"', '"M"')
            .replace('"Jo"', '"Mira"')
            .replace('"M"', '"Jo"')
        )
        data = sentence("x", "Jo thanked Mira.", flipped)
        self.assertTrue(
            all(
                r["match_status"] != "supported"
                for r in self.run_search([data], THANK)["results"]
            )
        )

    def test_same_occurrence_join_needs_no_canonical_identity(self):
        delta = sentence("single", "The speaker saw one event.", QUERY)
        res = self.run_search([delta])
        good = [
            r
            for r in res["results"]
            if r["kind"] == "path"
            and r["path_type"] == "facts"
            and r["match_status"] == "supported"
        ]
        self.assertEqual(len(good), 1)
        self.assertEqual(len(good[0]["evidence"]), 1)

    def test_neural_paths_bind_both_roles_and_only_relax_predicate_senses(self):
        alternate = QUERY.replace("thank-01", "appreciate-02").replace(
            "repair-01", "mend-01"
        )
        records = [
            sentence("thanks", "Mira thanked Jo.", THANK, names={"j": ("Jo", JO)}),
            sentence("repair", "Jo repaired P-17.", REPAIR, names={"j": ("Jo", JO)}),
            sentence(
                "exact1",
                "Mira appreciated Jo.",
                THANK.replace("thank-01", "appreciate-02"),
                names={"j": ("Jo", JO)},
            ),
            sentence(
                "exact2",
                "Jo mended P-17.",
                REPAIR.replace("repair-01", "mend-01"),
                names={"j": ("Jo", JO)},
            ),
            sentence(
                "wrong-bridge",
                "Someone else repaired P-17.",
                REPAIR,
                names={"j": ("Jo", dict(JO, entity="another-Jo"))},
            ),
            sentence(
                "reversed",
                "Jo thanked Mira.",
                THANK.replace(":ARG0 (m", ":ARG1 (m").replace(":ARG1 (j", ":ARG0 (j"),
                names={"j": ("Jo", JO)},
            ),
            sentence(
                "planned", "Jo planned to repair P-17.", PLAN, names={"j": ("Jo", JO)}
            ),
        ]
        result = self.run_search(records, alternate, kinds=["path"])
        facts = [r for r in result["results"] if r.get("path_type") == "facts"]
        pairs = {tuple(e["delta_id"] for e in r["evidence"]): r for r in facts}
        self.assertEqual(facts[0]["match_status"], "supported")
        self.assertEqual(
            set(pairs),
            {
                ("exact1", "exact2"),
                ("thanks", "exact2"),
                ("exact1", "repair"),
                ("thanks", "repair"),
            },
        )
        both = pairs["thanks", "repair"]
        self.assertEqual(both["match_status"], "partial")
        self.assertEqual(both["bridge"]["entity_id"], JO["entity"])
        self.assertEqual(
            [
                (d["query_predicate"], d["stored_predicate"])
                for d in both["predicate_differences"]
            ],
            [("appreciate-02", "thank-01"), ("mend-01", "repair-01")],
        )
        self.assertEqual(len(both["missing"]), 2)
        self.assertNotIn("s1.t appreciate-02", both["covered"])
        self.assertEqual(len(result["diagnostics"]["predicate_seed_ids"]), 2)

    def test_empty_graph_retains_sentence_and_offsets(self):
        data = sentence("x", "αβ", None, start=13)
        items = project_delta(data)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["kind"], "episode")
        self.assertEqual(items[0]["evidence"][0]["end"], 15)
        self.assertEqual(project_delta(data), items)
        other = sentence("y", "Private", THANK, collection="other")
        self.assertFalse(self.run_search([other])["results"])

    def test_native_directions_and_governed_edges(self):
        inside = "(p / pump :location (m / mill :mod (l / large)))"
        target = sentence("target", "A pump in a large mill.", inside)
        found = self.run_search([target], inside, kinds=["path"])["results"]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["match_status"], "supported")
        self.assertEqual(found[0]["forward"], [True, True])
        self.assertEqual([e["role"] for e in found[0]["edges"]], [":location", ":mod"])
        reverse = "(m / mill :location-of (p / pump) :mod (l / large))"
        found = self.run_search([target], reverse, kinds=["path"])["results"]
        self.assertEqual(found[0]["match_status"], "supported")
        mixed = "(m / mill :location-of (p / pump) :location-of (h / home))"
        odd = self.run_search(
            [sentence("m", "At the mill.", mixed)], mixed, kinds=["path"]
        )["results"][0]
        self.assertEqual(odd["forward"], [True, False])
        self.assertEqual(odd["edges"][0]["target"], odd["edges"][1]["target"])
        wrong = sentence(
            "wrong", "Unrelated.", "(p / pump :location-of (m / mill :mod (l / large)))"
        )
        self.assertFalse(self.run_search([wrong], inside, kinds=["path"])["results"])
        intended = sentence(
            "i",
            "Someone planned an installation.",
            "(z / plan-01 :ARG1 (i / install-01 :ARG1 " + inside + "))",
        )
        self.assertFalse(
            any(
                r["match_status"] == "supported"
                for r in self.run_search([intended], inside, kinds=["path"])["results"]
            )
        )
        neg = sentence(
            "n",
            "A negated observation.",
            "(i / install-01 :polarity - :ARG1 " + inside + ")",
        )
        self.assertFalse(
            any(
                r["match_status"] == "supported"
                for r in self.run_search([neg], inside, kinds=["path"])["results"]
            )
        )

    def test_nonverbal_relation_and_concept_can_seed_a_search(self):
        phrasing = "(p / pump :quant 4 :location (m / mill :mod (l / large)))"
        source = sentence("target", "Four pumps at a large mill.", phrasing)
        triple = next(
            r
            for r in project_delta(source)
            if r["kind"] == "triple" and r["edges"][0]["role"] == ":location"
        )

        class Index:
            def __init__(self, trigger):
                self.trigger = trigger
                self.calls = []

            def search_many(
                self, collection, revision, inputs, models, *, limit, kinds
            ):
                self.calls.append(inputs)
                return [
                    {"dense": [(triple["id"], 1.0)] if probe == self.trigger else []}
                    for probe in inputs
                ]

        for trigger in ("pump 4 :location mill", "large"):
            with self.subTest(trigger=trigger):
                index = Index(trigger)
                answer = self.run_search(
                    [source], phrasing, kinds=["triple"], index_override=index
                )
                self.assertEqual(len(index.calls), 1)
                self.assertEqual(index.calls[0], answer["diagnostics"]["seed_inputs"])
                self.assertEqual(len(set(index.calls[0])), len(index.calls[0]))
                self.assertIn(trigger, index.calls[0])
                self.assertEqual(answer["results"][0]["id"], triple["id"])
                query = answer["query"]
                self.assertEqual(query["patterns"], [])
                self.assertEqual(
                    [n["concept"] for n in query["concepts"]], ["pump", "mill", "large"]
                )
                self.assertIn(
                    {
                        "segment": "s1",
                        "source": "s1.p",
                        "role": ":location",
                        "target": "s1.m",
                    },
                    query["edges"],
                )
                self.assertIn(
                    {"segment": "s1", "source": "s1.p", "role": ":quant", "value": "4"},
                    query["attributes"],
                )

    def test_pretrained_scorer_selects_a_frontier_extension(self):
        d1 = sentence("a", "Mira thanked Jo.", THANK, names={"j": ("Jo", JO)})
        docs = [
            sentence(str(i), f"Repair record {i}.", REPAIR, names={"j": ("Jo", JO)})
            for i in range(24)
        ]
        wanted = docs[-1]["delta_id"]
        calls = []

        def scoring(prompt, documents):
            if "| Matched" in prompt:
                calls.append(len(documents))
            return [10 if "Repair record 23." in d else 0 for d in documents]

        reply = self.run_search(
            [d1, *docs], seed_ids=["a"], scoring=scoring, kinds=["path"]
        )
        self.assertIn(24, calls)
        best = next(r for r in reply["results"] if r["path_type"] == "facts")
        self.assertIn(wanted, [e["delta_id"] for e in best["evidence"]])

    def test_partial_parse_and_multiple_query_sentences(self):
        target = sentence("target", "Mira thanked Jo.", THANK)
        query = sentence("x", "Query", THANK)["segment"]
        for segments in (
            [dict(query, status="repaired")],
            [
                query,
                {"id": "s2", "start": 5, "end": 5, "graph": None, "status": "backoff"},
            ],
        ):
            with self.subTest(segments=segments):
                found = self.run_search(
                    [target], THANK, kinds=["fact"], segments=segments
                )["results"]
                self.assertEqual(found[0]["match_status"], "partial")
                self.assertTrue(found[0]["missing"])
        target["segment"]["status"] = "repaired"
        found = self.run_search([target], THANK, kinds=["fact"])["results"]
        self.assertEqual(found[0]["match_status"], "partial")

    def test_name_and_stored_memory_kinds(self):
        oslo = '(c / city :name (n / name :op1 "Oslo"))'
        homes = [
            sentence("x", "Oslo.", oslo),
            sentence("y", "Rome.", oslo.replace("Oslo", "Rome")),
        ]
        found = self.run_search(homes, oslo, kinds=["concept"])["results"]
        self.assertEqual(found[0]["node"]["name"], "Oslo")
        self.assertFalse(
            any(
                r["node"]["name"] == "Rome" and r["match_status"] == "concept_match"
                for r in found
            )
        )
        other = [
            {"collection": "lab", "kind": k, "id": k, "text": "Oslo", "evidence": []}
            for k in ("procedure", "group")
        ]
        for k in ("group", "procedure"):
            self.assertEqual(
                [
                    r["kind"]
                    for r in self.run_search(
                        homes, oslo, kinds=[k], extra_records=other
                    )["results"]
                ],
                [k],
            )

    def test_unknown_and_legacy_reference_decisions(self):
        src = sentence(
            "r",
            "Mira thanked Jo.",
            THANK,
            names={"j": ("Jo", {"action": "create", "entity": "j"})},
        )
        roles = next(r for r in project_delta(src) if r["kind"] == "fact")["roles"]
        self.assertEqual(
            next(r for r in roles if r["role"] == ":ARG1")["entity_id"], "j"
        )
        src["mentions"][0]["resolution"] = {"state": "pending", "entity": None}
        roles = next(r for r in project_delta(src) if r["kind"] == "fact")["roles"]
        self.assertIsNone(next(r for r in roles if r["role"] == ":ARG1")["entity_id"])


if __name__ == "__main__":
    unittest.main()
