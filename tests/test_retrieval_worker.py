import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

from text_to_graph.graph import Segment, SemanticGraph
from text_to_graph.ingestion import ingest_passage
from text_to_graph.retrieval_store import Repository
from text_to_graph.retrieval_worker import Worker, episode_groups
from text_to_graph.store import Store, configured_store


class Models:
    def dense(self, texts):
        return [[1.0, 0.0] if "pump" in t else [0.0, 1.0] for t in texts]


class Index:
    def __init__(self):
        self.staged = {}
        self.fail = False

    def stage(
        self, collection, generation, records, models, *, previous_generation=None
    ):
        self.staged[generation] = [r["id"] for r in records]
        if self.fail:
            raise RuntimeError("interrupted vector stage")

    def discard(self, collection, generation):
        self.staged.pop(generation, None)


class EpisodeTreeTests(unittest.TestCase):
    def test_every_sentence_reachable_in_source_order_and_ids_repeat(self):
        episodes = [
            {
                "id": str(i),
                "text": f"episode {i}",
                "start": i * 10,
                "end": i * 10 + 9,
                "evidence": [{"delta_id": str(i)}],
            }
            for i in range(15)
        ]
        vectors = [[1.0, 0.0]] * 6 + [[0.0, 1.0]] * 4 + [[1.0, 0.0]] * 5
        groups = episode_groups("c", "source", episodes, vectors)
        self.assertEqual(groups, episode_groups("c", "source", episodes, vectors))
        by_id = {g["id"]: g for g in groups}

        def leaves(node):
            if node not in by_id:
                return [node]
            return [leaf for child in by_id[node]["children"] for leaf in leaves(child)]

        self.assertEqual(leaves(groups[-1]["id"]), [e["id"] for e in episodes])
        self.assertEqual(episode_groups("c", "source", episodes[:1], vectors[:1]), [])
        self.assertEqual(len(by_id), len(groups))
        self.assertGreater(len(groups), 1)
        self.assertEqual(groups[-1]["leaf_count"], 15)
        self.assertAlmostEqual(groups[-1]["dense_vector"][0], 11 / 15)


@unittest.skipUnless(
    os.getenv("TTG_TEST_NEO4J") == "1", "enable isolated Neo4j retrieval worker tests"
)
class WorkerStorageTests(unittest.TestCase):
    def setUp(self):
        self.col = "eval-retrieval-" + uuid4().hex
        self.store = configured_store()
        self.repo = Repository(self.store)
        self.repo.setup()
        self.index = Index()
        self.worker = Worker(self.repo, self.index, Models())

    def ingest(self, text, seq=0, source="source"):
        def parse(raw, ident, a, b):
            return Segment(
                ident, a, b, "ok", SemanticGraph.from_penman("(p / pump)", ident)
            )

        return ingest_passage(
            self.store,
            text,
            source,
            seq,
            self.col,
            parser=parse,
            coref=False,
            dense=False,
        )["delta_ids"]

    def procedure(self, text):
        with self.store.session() as s:
            s.run(
                """
                MERGE (p:Procedure {collection:$c,id:'service'})
                SET p.name='Service',p.text=$text,p.steps=['isolate','replace']
            """,
                c=self.col,
                text=text,
            ).consume()

    def test_backfill_retries_revision_pinning_and_native_children(self):
        ids = self.ingest("The pump broke. It rattled.")
        # Simulate a populated database from before the queue marker existed.
        with self.store.session() as s:
            s.run(
                "MATCH (:TTGCollection {id:$c})-[:TTG_SOURCE]->(s) REMOVE s.retrieval_dirty",
                c=self.col,
            ).consume()
        self.assertEqual(self.repo.progress(self.col)["pending_sources"], ["source"])
        self.assertEqual(self.worker.run_once(self.col), 1)
        rev, old = self.repo.snapshot(self.col)
        self.assertEqual({r["id"] for r in old if r["kind"] == "episode"}, set(ids))
        group = next(r for r in old if r["kind"] == "group")
        self.assertEqual(group["children"], ids)
        self.assertEqual(self.worker.run_once(self.col), 0)
        self.assertEqual(self.ingest("The pump broke. It rattled."), ids)
        self.assertEqual(self.worker.run_once(self.col), 0)
        with self.store.session() as s:
            children = s.run(
                """
                MATCH (:TTGRetrievalGeneration {id:$gen})-[:TTG_USES_BLOCK]->()
                    -[:TTG_RECORD]->(g:TTGEpisodeGroup {record_id:$group})-[e:TTG_EPISODE_CHILD]->(leaf)
                    -[:TTG_EPISODE_DELTA]->(d:TTGDelta)
                WHERE leaf.record_id=d.id RETURN d.id ORDER BY e.ordinal
            """,
                gen=rev,
                group=group["id"],
            ).value()
        self.assertEqual(children, ids)
        self.ingest("Service finished.", 1)
        self.index.fail = True
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.worker.run_once(self.col)
        self.assertEqual(self.repo.snapshot(self.col), (rev, old))
        self.assertTrue(self.repo.progress(self.col)["pending"])
        self.assertEqual(list(self.index.staged), [rev])
        self.index.fail = False
        self.assertEqual(self.worker.run_once(self.col), 1)
        new, records = self.repo.snapshot(self.col)
        self.assertNotEqual(new, rev)
        self.assertEqual(len([r for r in records if r["kind"] == "episode"]), 3)
        self.assertEqual(self.repo.snapshot(self.col, rev), (rev, old))
        with self.assertRaises(KeyError):
            self.repo.snapshot(self.col + "other", rev)

    def test_procedure_only_edit_and_remove(self):
        self.procedure("Clean the pump.")
        self.assertTrue(self.repo.progress(self.col)["procedures_changed"])
        self.assertEqual(self.worker.run_once(self.col), 1)
        old, original = self.repo.snapshot(self.col)
        self.assertEqual(original[0]["steps"], ["isolate", "replace"])
        self.procedure("Inspect the pump.")
        self.worker.run_once(self.col)
        new, updated = self.repo.snapshot(self.col)
        self.assertNotEqual(new, old)
        self.assertEqual(original[0]["id"], updated[0]["id"])
        self.assertIn("Inspect", updated[0]["text"])
        with self.store.session() as s:
            s.run("MATCH (p:Procedure {collection:$c}) DELETE p", c=self.col).consume()
        self.assertEqual(self.worker.run_once(self.col), 1)
        self.assertEqual(self.repo.snapshot(self.col)[1], [])
        self.assertEqual(self.repo.snapshot(self.col, old), (old, original))

    def test_ingest_during_indexing_stays_queued(self):
        first = self.ingest("The pump broke.")
        stage = self.index.stage
        second = []

        def concurrent_ingest(*args, **kwargs):
            second.extend(self.ingest("The mechanic arrived.", 1))
            stage(*args, **kwargs)

        with patch.object(self.index, "stage", side_effect=concurrent_ingest):
            self.assertEqual(self.worker.run_once(self.col), 1)
        previous, old = self.repo.snapshot(self.col)
        self.assertEqual([r["id"] for r in old if r["kind"] == "episode"], first)
        progress = self.repo.progress(self.col)
        self.assertEqual(progress["pending_sources"], ["source"])
        self.assertLess(progress["indexed_order"], progress["latest_order"])
        self.assertEqual(self.worker.run_once(self.col), 1)
        revision, rows = self.repo.snapshot(self.col)
        self.assertNotEqual(revision, previous)
        self.assertEqual(
            {r["id"] for r in rows if r["kind"] == "episode"}, set(first + second)
        )
        self.assertEqual(self.repo.snapshot(self.col, previous), (previous, old))
        self.assertFalse(self.repo.progress(self.col)["pending"])

    def test_revision_rebuilds_old_mentions_in_only_the_affected_source(self):
        writer = Store(self.store.driver, self.store.database)
        writer.resolver_version = 3
        graphs = {
            "A cup hit a bowl.": "(h / hit-01 :ARG0 (c / cup) :ARG1 (b / bowl))",
            "It cracked.": "(c / crack-02 :ARG1 (i / it))",
            "Only the cup cracked.": "(c / crack-02 :ARG1 (x / cup :mod (o / only)))",
        }

        class NoClusters:
            def clusters(self, text):
                return []

        def submit(text, seq, source):
            def parse(raw, ident, a, b):
                return Segment(
                    ident, a, b, "ok", SemanticGraph.from_penman(graphs[raw], ident)
                )

            return ingest_passage(
                writer,
                text,
                source,
                seq,
                self.col,
                parser=parse,
                dense=False,
                models=NoClusters(),
            )["delta_ids"][0]

        submit("A cup hit a bowl.", 0, "a")
        original = submit("It cracked.", 1, "a")

        def binding(records):
            return next(
                r["node"]["entity_id"]
                for r in records
                if r["kind"] == "concept"
                and r["delta_id"] == original
                and r["node"]["concept"] == "it"
            )

        self.worker.run_once(self.col)
        old, records = self.repo.snapshot(self.col)
        self.assertIsNone(binding(records))
        submit("Only the cup cracked.", 0, "b")
        self.assertEqual(self.repo.progress(self.col)["pending_sources"], ["b"])
        self.worker.run_once(self.col)
        self.assertIsNone(binding(self.repo.snapshot(self.col)[1]))
        submit("Only the cup cracked.", 2, "a")
        self.assertEqual(self.repo.progress(self.col)["pending_sources"], ["a"])
        self.worker.run_once(self.col)
        self.assertIsNotNone(binding(self.repo.snapshot(self.col)[1]))
        self.assertIsNone(binding(self.repo.snapshot(self.col, old)[1]))

    def test_lease_exclusion_and_recovery(self):
        self.ingest("The pump rattled.")
        with ThreadPoolExecutor(2) as pool:
            claims = list(
                pool.map(lambda _: self.repo.claim(self.col, None)[0], range(2))
            )
        self.assertEqual(len([v for v in claims if v]), 1)
        winner = next(v for v in claims if v)
        with self.store.session() as s:
            s.run(
                "MATCH (s:TTGRetrievalState {id:$c}) SET s.expires=0", c=self.col
            ).consume()
        self.worker.run_once(self.col)
        self.assertFalse(self.repo.publish(self.repo.inputs(self.col), winner, {}))
        self.assertIsNotNone(self.repo.snapshot(self.col)[0])
