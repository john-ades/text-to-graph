import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation/persistence"))
from grounding_corpus import gum_sentence
from semantic_holdout import freeze_precision
from semantic_scorecard import certify, decisions, paired_yield
from semantic_stream_review import shared_packet


class AuditTests(unittest.TestCase):
    def test_evaluation_preserves_identity_and_discourse_chain(self):
        sentence = gum_sentence(
            "# text = Chaplin waved\n1\tChaplin\t_\t_\t_\t_\t0\t_\t_\tEntity=(197-person-new-cf9-1-sgl-Charlie_Chaplin)\n2\twaved\t_\t_\t_\t_\t1\t_\t_\t_"
        )
        self.assertEqual(sentence["mentions"], [[0, 7, "197"]])
        self.assertEqual(
            sentence["annotations"][0],
            {
                "span": [0, 7],
                "chain": "197",
                "type": "person",
                "minspan": "1",
                "identity": "Charlie_Chaplin",
            },
        )

    def test_disagreements_and_unsupported_acceptances(self):
        yes = {"x": {"verdict": "same"}}
        no = {"x": {"verdict": "insufficient"}}
        with self.assertRaises((KeyError, ValueError)):
            decisions({"x": {}}, yes, no)
        self.assertEqual(decisions({"x": {}}, yes, no, no), {"x": "insufficient"})

    def test_one_independent_acceptance_per_source_and_protected_yield(self):
        docs = [
            {"doc": str(i), "source": str(i), "genre": g}
            for i, g in enumerate(("literary", "factual", "technical", "dialogue"))
        ]
        rows = [
            {
                "item": d["doc"],
                "doc": d["doc"],
                "sentence": 0,
                "span": [0, 2],
                "head": [0, 2],
                "exact_correct": False,
            }
            for d in docs
        ]
        labels = {d["doc"]: "same" for d in docs}
        policy = {
            "precision_looks": [400],
            "alpha_per_look": [0.025],
            "minimum_pooled_precision": 0.99,
            "minimum_lower_bound": 0.99,
        }
        self.assertFalse(certify(rows * 100, labels, docs, policy, set())["passed"])
        with self.assertRaises(ValueError):
            certify(rows, labels, docs, policy, {"0"})
        self.assertFalse(paired_yield(rows, rows[1:], labels)["preserved"])

    def test_packet_excludes_reassignment_triggered_by_target_commit(self):
        docs = [
            {
                "doc": "one",
                "sentences": [{"text": "Ada arrived."}, {"text": "She spoke."}],
            }
        ]
        before = {"commit_order": 1, "revision": 0, "entity": "ada", "action": "create"}
        revision = {"commit_order": 2, "revision": 1, "entity": "bea"}
        current = {
            "commit_order": 2,
            "revision": 0,
            "entity": "ada",
            "action": "link",
            "candidates": ["ada"],
        }
        observations = [
            {
                "primary": None,
                "doc": "one",
                "sentence": 0,
                "span": [0, 3],
                "decisions": [before, revision],
            },
            {
                "primary": None,
                "doc": "one",
                "sentence": 1,
                "span": [0, 3],
                "decisions": [current],
            },
        ]
        items, _ = shared_packet(docs, {"arm": observations})
        self.assertEqual(
            next(iter(items.values()))["prior_mentions_of_proposed_entity"], [[0, 0, 3]]
        )

    def test_renamed_prior_text_is_ineligible_for_certification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior = {
                "doc": "old",
                "source": "source-one",
                "sentences": [{"text": "Ada spoke."}],
            }
            (root / "old.json").write_text(json.dumps({"splits": {"dev": [prior]}}))
            new = {
                "doc": "renamed",
                "source": "source-two",
                "genre": "factual",
                "text": "ADA   SPOKE.",
            }
            (root / "new.jsonl").write_text(json.dumps(new))
            with self.assertRaisesRegex(ValueError, "duplicate text"):
                freeze_precision(root / "new.jsonl", [root / "old.json"])
