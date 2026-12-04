"""Independent retrieval channels, snapshot isolation, and pinned model parity."""

import math
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

import torch
from qdrant_client import QdrantClient

from text_to_graph.pipeline import ModelUnavailable
from text_to_graph.retrieval_index import SearchIndex, sparse_vector
from text_to_graph.retrieval_models import RetrievalModels, retrieval_checkpoint


class DistinctSignals:
    """Make each channel's winner disjoint at limit 1."""

    index_version = "controlled-v1"

    def __init__(self):
        self.embedded = []

    def dense(self, texts):
        self.embedded.extend(texts)
        return [
            [1.0, 0.0] + [0.0] * 382
            if text in ("marker", "dense target")
            else [0.0, 1.0] + [0.0] * 382
            for text in texts
        ]

    def colbert(self, texts, *, query=False):
        a, b = [1.0, 0.0] + [0.0] * 94, [0.0, 1.0] + [0.0] * 94
        return [[a, b] if query or text == "token alignment" else [a] for text in texts]


class SearchIndexTests(unittest.TestCase):
    def setUp(self):
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.index = SearchIndex(client=self.client)
        self.models = DistinctSignals()
        self.records = [
            {"id": "s", "kind": "entity", "text": "marker exact"},
            {"id": "d", "kind": "fact", "text": "dense target"},
            {"id": "c", "kind": "fact", "text": "token alignment"},
        ]

    def test_each_lane_can_contribute_an_exclusive_top_hit(self):
        self.index.stage("one", "v1", self.records, self.models)
        hits = self.index.search("one", "v1", "marker", self.models, limit=1)
        self.assertEqual(
            {k: v[0][0] for k, v in hits.items()},
            {"sparse": "s", "dense": "d", "colbert": "c"},
        )
        filtered = self.index.search(
            "one", "v1", "marker", self.models, kinds=["entity"]
        )
        self.assertEqual({i for lane in filtered.values() for i, _ in lane}, {"s"})

    def test_search_many_orders_deduplicates_and_bounds_requests(self):
        self.index.stage("one", "v1", self.records, self.models)
        queries = ["marker", "", "!!!", "marker", "dense target", "   "]
        queries.extend(f"extra term {i}" for i in range(10))
        options = {"kinds": ["fact"], "limit": 2}
        expected = [
            self.index.search("one", "v1", text, self.models, **options)
            for text in queries
        ]
        with (
            patch.object(self.models, "dense", wraps=self.models.dense) as dense,
            patch.object(self.models, "colbert", wraps=self.models.colbert) as colbert,
            patch.object(
                self.client, "query_batch_points", wraps=self.client.query_batch_points
            ) as send,
        ):
            actual = self.index.search_many(
                "one", "v1", iter(queries), self.models, **options
            )

        self.assertEqual(actual, expected)
        self.assertEqual(actual[1], {"sparse": [], "dense": [], "colbert": []})
        self.assertEqual(actual[2]["sparse"], [])
        self.assertTrue(actual[2]["dense"] and actual[2]["colbert"])
        self.assertIsNot(actual[0]["dense"], actual[3]["dense"])
        distinct = list(dict.fromkeys(q for q in queries if q.strip()))
        batches = [distinct[:8], distinct[8:]]
        self.assertEqual([call.args[0] for call in dense.call_args_list], batches)
        self.assertEqual([call.args[0] for call in colbert.call_args_list], batches)
        self.assertTrue(all(call.kwargs["query"] for call in colbert.call_args_list))
        self.assertEqual(
            [len(call.kwargs["requests"]) for call in send.call_args_list], [23, 15]
        )

    def test_search_many_empty_and_arity(self):
        empty = {"sparse": [], "dense": [], "colbert": []}
        for queries, options in [
            ([], {}),
            ([" ", ""], {}),
            (["marker"], {"limit": 0}),
            (["marker"], {"kinds": []}),
        ]:
            self.assertEqual(
                self.index.search_many("one", "v1", queries, self.models, **options),
                [empty for _ in queries],
            )
        self.assertEqual(self.models.embedded, [])
        with (
            patch.object(self.models, "dense", return_value=[]),
            self.assertRaises(ValueError),
        ):
            self.index.search_many("one", "v1", ["marker"], self.models)
        with (
            patch.object(self.client, "query_batch_points", return_value=[]),
            self.assertRaises(ValueError),
        ):
            self.index.search("one", "v1", "marker", self.models)

    def test_generation_reuse_scope_retries_and_discard(self):
        self.index.stage("one", "v1", self.records, self.models)
        updated = [self.records[0], dict(self.records[1], text="changed")]
        self.models.embedded.clear()
        self.assertEqual(
            self.index.stage(
                "one", "v2", updated, self.models, previous_generation="v1"
            ),
            2,
        )
        self.assertEqual(self.models.embedded, ["changed"])
        self.index.stage("one", "v2", updated, self.models, previous_generation="v1")
        self.index.stage(
            "other", "v1", [dict(self.records[2], id="other")], self.models
        )
        self.assertEqual(self.client.count(self.index.name).count, 6)
        hits = self.index.search("one", "v2", "marker", self.models)
        self.assertEqual({i for lane in hits.values() for i, _ in lane}, {"s", "d"})
        self.index.discard("one", "v2")
        hits = self.index.search("one", "v1", "marker", self.models)
        self.assertEqual(
            {i for lane in hits.values() for i, _ in lane}, {"s", "d", "c"}
        )
        self.assertEqual(self.client.count(self.index.name).count, 4)

    def test_sparse_norm_and_exact_compound_term(self):
        s = sparse_vector("P-17 P-17")
        self.assertEqual(sparse_vector("p-17").indices, s.indices)
        self.assertEqual(len(s.indices), 3)
        self.assertAlmostEqual(sum(v * v for v in s.values), 1)
        self.assertEqual(sparse_vector("!").indices, [])

    def test_group_density_uses_centroid_and_invalidates_previous_vectors(self):
        centroid = [1.0, 0.0] + [0.0] * 382
        updated = [0.0, 1.0] + [0.0] * 382
        group = {
            "id": "g",
            "kind": "group",
            "text": "constant",
            "dense_vector": centroid,
        }
        self.index.stage("one", "v1", [group], self.models)
        self.index.stage(
            "one",
            "v2",
            [dict(group, dense_vector=updated)],
            self.models,
            previous_generation="v1",
        )
        self.assertEqual(self.models.embedded, [])
        self.assertAlmostEqual(
            self.index.search("one", "v1", "marker", self.models)["dense"][0][1], 1.0
        )
        self.assertAlmostEqual(
            self.index.search("one", "v2", "marker", self.models)["dense"][0][1], 0.0
        )


class FrozenModelTests(unittest.TestCase):
    def test_offline_colbert_model_card_and_cross_encoder(self):
        try:
            retrieval_checkpoint("colbert")
            retrieval_checkpoint("cross_encoder")
        except ModelUnavailable as exc:
            self.skipTest(str(exc))
        torch.set_num_threads(min(3, torch.get_num_threads()))
        m = RetrievalModels()
        q = "Which planet is known as the Red Planet?"
        docs = [
            "Venus is often called Earth's twin because of its similar size and proximity.",
            "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
            "Jupiter, the largest planet in our solar system, has a prominent red spot.",
            "Saturn, famous for its rings, is sometimes mistaken for the Red Planet.",
        ]
        query = torch.tensor(m.colbert([q], query=True)[0])
        documents = m.colbert(docs)
        self.assertEqual(tuple(query.shape), (32, 96))
        self.assertEqual(len(documents[0]), 17)
        scores = [
            (query @ torch.tensor(doc).T).max(-1).values.sum().item()
            for doc in documents
        ]
        # Reference values published in the pinned AnswerAI model card.
        for score, reference in zip(scores, (30.5692, 31.4895, 31.3029, 31.3072)):
            self.assertAlmostEqual(score, reference, delta=0.01)
        ranked = m.rerank(q, docs)
        self.assertEqual(ranked.index(max(ranked)), 1)
        self.assertTrue(all(math.isfinite(score) for score in ranked))

    @unittest.skipUnless(
        os.environ.get("TTG_LIVE_QDRANT_TESTS") == "1",
        "set TTG_LIVE_QDRANT_TESTS=1 to exercise the loopback service",
    )
    def test_live_service_with_real_models(self):
        torch.set_num_threads(min(3, torch.get_num_threads()))
        m = RetrievalModels()
        index = SearchIndex(collection_name=f"ttg_test_{uuid4().hex}")
        rows = [
            {
                "id": "mars",
                "kind": "fact",
                "text": "Mars is the planet traditionally known as the Red Planet.",
            },
            {
                "id": "venus",
                "kind": "fact",
                "text": "Venus is similar in size to Earth.",
            },
            {
                "id": "maint",
                "kind": "episode",
                "text": "The night shift serviced the feed pump.",
            },
            {
                "id": "power",
                "kind": "procedure",
                "text": "Turn off power before opening the enclosure.",
            },
            {
                "id": "prime",
                "kind": "procedure",
                "text": "Before starting P-17, prime the inlet line.",
            },
        ]
        self.addCleanup(index.client.close)
        self.addCleanup(index.client.delete_collection, index.name)
        self.assertEqual(index.stage("local", "source-v1", rows, m), len(rows))
        self.assertEqual(
            index.stage("local", "source-v2", rows, m, previous_generation="source-v1"),
            len(rows),
        )
        hits = index.search(
            "local", "source-v2", "Which planet is known as the Red Planet?", m, limit=1
        )
        self.assertEqual({lane[0][0] for lane in hits.values()}, {"mars"})
        hits = index.search(
            "local",
            "source-v2",
            "How do I get the pump ready for startup?",
            m,
            limit=1,
            kinds=["episode", "procedure"],
        )
        self.assertEqual(
            {k: v[0][0] for k, v in hits.items()},
            {"sparse": "maint", "dense": "power", "colbert": "prime"},
        )
        queries = [
            "How do I get the pump ready for startup?",
            "Which planet is the Red Planet?",
        ]
        batched = index.search_many("local", "source-v2", queries, m, limit=1)
        for text, multiple in zip(queries, batched, strict=True):
            single = index.search("local", "source-v2", text, m, limit=1)
            for lane in single:
                self.assertEqual(multiple[lane][0][0], single[lane][0][0])
                self.assertAlmostEqual(
                    multiple[lane][0][1], single[lane][0][1], delta=1e-4
                )


if __name__ == "__main__":
    unittest.main()
