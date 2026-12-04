import unittest
from unittest.mock import patch

from text_to_graph import models
from text_to_graph.graph import Builder
from text_to_graph.pipeline import Passage, assemble
from text_to_graph.routing import alternate
from text_to_graph.transfers import belief_reading, word_mention


class Repairs(unittest.TestCase):
    def parse(self, lang, text):
        p = Passage(
            Builder(text),
            0,
            text,
            {"language": lang, "start": 0, "routing_status": "explicit", "stages": {}},
            models.parser(lang)(text),
        )
        with (
            patch.object(
                models,
                "classify_occurrences",
                side_effect=lambda t, c, opts, i: dict.fromkeys(
                    c, "non_event" if "event" in opts else opts[0]
                ),
            ),
            patch.object(models, "read_roles", return_value={}),
        ):
            assemble(p)
        return p.builder

    def test_discussing_words_and_reporting_direct_speech(self):
        for text, expected in [
            ("The expression “buy a book” is common.", True),
            ("Marta said, “buy a book.”", False),
        ]:
            with self.subTest(text=text):
                a = text.index("buy")
                self.assertEqual(word_mention(text, a, a + 3), expected)

    def test_german_disbelief_keeps_polarity_and_no_sale(self):
        b = self.parse("de", "Anna kauft ihm die Geschichte nicht ab.")
        event = next(n for n in b.nodes.values() if n["canonical_id"] == "BELIEVE")
        self.assertEqual(event["scope"]["polarity"], "negative")
        self.assertEqual(
            {
                e["predicate"]: b.nodes[e["target"]]["label"]
                for e in b.graph.edges
                if e["source"] == event["id"]
            },
            {"BELIEVER": "Anna", "CONTENT": "Geschichte"},
        )
        self.assertFalse(any(n["canonical_id"] == "SALE" for n in b.nodes.values()))
        self.assertFalse(
            belief_reading(
                "de",
                "Geschichte",
                "Der Verlag kauft die Geschichte für 100 Euro ab.",
                separated=True,
            )
        )

    def test_refusal_chain(self):
        b = self.parse(
            "it", "Il sindaco ha dichiarato che Luca ha rifiutato di vendere la casa."
        )
        report, refusal, sale = (
            next(n for n in b.nodes.values() if n["canonical_id"] == sense)
            for sense in ("REPORT", "REFUSE", "SALE")
        )
        links = {(e["source"], e["predicate"], e["target"]) for e in b.graph.edges}
        self.assertIn((report["id"], "CONTENT", refusal["id"]), links)
        self.assertIn((refusal["id"], "ACTIVITY", sale["id"]), links)
        self.assertNotIn((report["id"], "CONTENT", sale["id"]), links)
        self.assertEqual(sale["scope"]["modality"], "embedded")

    def test_membership_does_not_include_position_in_organization(self):
        b = self.parse("fr", "Lucie a rejoint le laboratoire comme directrice.")
        event = next(
            n for n in b.nodes.values() if n["canonical_id"] == "JOIN_ORGANIZATION"
        )
        self.assertEqual(
            {
                e["predicate"]: b.nodes[e["target"]]["label"]
                for e in b.graph.edges
                if e["source"] == event["id"]
            },
            {
                "MEMBER": "Lucie",
                "ORGANIZATION": "laboratoire",
                "POSITION": "directrice",
            },
        )

    def test_scoped_questions_with_separate_speakers(self):
        french = self.parse(
            "fr", "Marta dit qu’Inès demande si Bruno a reporté le vote."
        )
        links = {
            (
                french.nodes[e["source"]]["label"],
                e["predicate"],
                french.nodes[e["target"]]["label"],
            )
            for e in french.graph.edges
            if e["predicate"] in {"SPEAKER", "CONTENT"}
        }
        self.assertEqual(
            links,
            {
                ("dit", "SPEAKER", "Marta"),
                ("demande", "SPEAKER", "Inès"),
                ("dit", "CONTENT", "demande"),
                ("demande", "CONTENT", "reporté"),
            },
        )
        russian = self.parse(
            "ru", "Марта спросила, починила ли Лена лампу, а Павел заменил выключатель."
        )
        self.assertEqual(
            [
                russian.nodes[e["target"]]["label"]
                for e in russian.graph.edges
                if e["predicate"] == "CONTENT"
            ],
            ["починила"],
        )

    def test_confusable_alternate_can_be_below_runner_up(self):
        scores = [
            {"lang": "ms", "score": 0.32},
            {"lang": "tr", "score": 0.15},
            {"lang": "id", "score": 0.09},
        ]
        self.assertEqual(alternate(scores), scores[2])
        self.assertIsNone(alternate([{"lang": "ms", "score": 0.91}, scores[2]]))
