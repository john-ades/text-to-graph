from unittest import TestCase
from unittest.mock import patch

from text_to_graph import models
from text_to_graph.graph import Builder
from text_to_graph.native import NativeParser, Sentence, Word
from text_to_graph.pipeline import Passage, assemble


def passage(text, rows, lang="de"):
    cursor = 0
    words = []
    for index, (surface, lemma, pos, head, dep) in enumerate(rows, 1):
        start = text.index(surface, cursor)
        cursor = start + len(surface)
        words.append(Word(index, head, dep, pos, lemma, start, cursor))
    doc = NativeParser(lambda _: [Sentence(0, text, words)], "fixture")(text)
    return Passage(
        Builder(text),
        0,
        text,
        {"language": lang, "start": 0, "routing_status": "explicit", "stages": {}},
        doc,
    )


class ClauseReadings(TestCase):
    def test_recipient_attached_to_french_gift_object(self):
        text = "Marie a donné un livre à Luc."
        p = Passage(
            Builder(text),
            0,
            text,
            {"language": "fr", "start": 0, "routing_status": "explicit", "stages": {}},
            models.parser("fr")(text),
        )
        with patch.object(
            models,
            "classify_occurrences",
            side_effect=lambda text, candidates, *args: dict.fromkeys(
                candidates, "non_event"
            ),
        ):
            assemble(p)
        gift = next(
            n["id"] for n in p.builder.graph.nodes if n["canonical_id"] == "GIFT"
        )
        roles = {
            edge["predicate"]: p.builder.nodes[edge["target"]]["label"]
            for edge in p.builder.graph.edges
            if edge["source"] == gift
        }
        self.assertEqual(roles, {"GIVER": "Marie", "ITEM": "livre", "RECIPIENT": "Luc"})

    def test_question_with_open_lender(self):
        p = passage(
            "Wer verleiht das Buch?",
            [
                ("Wer", "wer", "PRON", 2, "nsubj"),
                ("verleiht", "verleihen", "VERB", 0, "root"),
                ("das", "der", "DET", 4, "det"),
                ("Buch", "Buch", "NOUN", 2, "obj"),
                ("?", "?", "PUNCT", 2, "punct"),
            ],
        )
        with patch.object(models, "read_roles", return_value={}):
            assemble(p)
        events = [n for n in p.builder.graph.nodes if n["canonical_id"] == "LOAN"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["scope"]["modality"], "questioned")
        self.assertTrue(
            any(
                u.get("role") == "LENDER" and u["kind"] == "open_role"
                for u in p.builder.graph.unresolved
            )
        )
        self.assertFalse(any(e["predicate"] == "LENT" for e in p.builder.graph.edges))

    def test_all_noun_batches_and_repeated_occurrences(self):
        text = " ".join(["Analyse"] * 10)
        p = passage(text, [("Analyse", "Analyse", "NOUN", 0, "root")] * 10)

        def classify(text, items, choices, instructions):
            return {
                k: "event" if a == 0 else "non_event" for k, (a, z) in items.items()
            }

        with patch.object(
            models, "classify_occurrences", side_effect=classify
        ) as model:
            assemble(p)
        self.assertEqual([len(call.args[1]) for call in model.call_args_list], [8, 2])
        self.assertEqual(len(p.builder.graph.tokens), 10)
        self.assertEqual(sum(n["kind"] == "mention" for n in p.builder.graph.nodes), 10)
        self.assertEqual(sum(n["kind"] == "event" for n in p.builder.graph.nodes), 1)

    def test_failed_batch_retains_source(self):
        p = passage("Analyse", [("Analyse", "Analyse", "NOUN", 0, "root")])
        with patch.object(
            models, "classify_occurrences", side_effect=ValueError("invalid record")
        ):
            assemble(p)
        self.assertEqual(p.route["stages"]["nominal_events"]["status"], "unavailable")
        self.assertEqual(p.builder.graph.unresolved[0]["kind"], "nominal_reading")

    def test_nested_speakers_and_polarity(self):
        p = passage(
            "Marta sagt Inez fragt Bruno verkauft Bücher",
            [
                ("Marta", "Marta", "PROPN", 2, "nsubj"),
                ("sagt", "sagen", "VERB", 0, "root"),
                ("Inez", "Inez", "PROPN", 4, "nsubj"),
                ("fragt", "fragen", "VERB", 2, "ccomp"),
                ("Bruno", "Bruno", "PROPN", 6, "nsubj"),
                ("verkauft", "verkaufen", "VERB", 4, "ccomp"),
                ("Bücher", "Buch", "NOUN", 6, "obj"),
            ],
        )
        assemble(p)
        by_label = {
            n["label"]: n for n in p.builder.graph.nodes if n["kind"] == "event"
        }
        sale = by_label["verkauft"]
        question = by_label["fragt"]
        self.assertEqual(sale["scope"]["modality"], "questioned")
        self.assertEqual(sale["scope"]["reported_by"], question["id"])
        self.assertEqual(
            p.builder.nodes[sale["scope"]["attributed_to"]]["label"], "Inez"
        )
        self.assertEqual(question["scope"]["reported_by"], by_label["sagt"]["id"])
        sold = next(e for e in p.builder.graph.edges if e["predicate"] == "SOLD")
        self.assertEqual(sold["scope"], sale["scope"])

    def test_negated_report_withholds_attribution(self):
        p = passage(
            "Ada sagt nicht Tom verleiht Bücher",
            [
                ("Ada", "Ada", "PROPN", 2, "nsubj"),
                ("sagt", "sagen", "VERB", 0, "root"),
                ("nicht", "nicht", "PART", 2, "neg"),
                ("Tom", "Tom", "PROPN", 5, "nsubj"),
                ("verleiht", "verleihen", "VERB", 2, "ccomp"),
                ("Bücher", "Buch", "NOUN", 5, "obj"),
            ],
        )
        with patch.object(models, "read_roles", return_value={}):
            assemble(p)
        scope = next(
            n["scope"] for n in p.builder.graph.nodes if n["canonical_id"] == "LOAN"
        )
        self.assertEqual(scope["modality"], "unknown")
        self.assertNotIn("attributed_to", scope)

    def test_classifier_failure_keeps_later_batches(self):
        text = " ".join(["Versuch"] * 9)
        p = passage(text, [("Versuch", "Versuch", "NOUN", 0, "root")] * 9)
        with patch.object(
            models,
            "classify_occurrences",
            side_effect=[ValueError("invalid schema"), {"n0": "event"}],
        ):
            assemble(p)
        self.assertEqual(len(p.builder.graph.tokens), 9)
        self.assertEqual(p.route["stages"]["nominal_events"]["status"], "unavailable")
        self.assertEqual(p.route["stages"]["nominal_events"]["calls"], 2)
        self.assertEqual(
            sum(n.get("nominal_reading") == "unclear" for n in p.builder.graph.nodes), 8
        )
        self.assertEqual(
            sum(n.get("nominal_reading") == "event" for n in p.builder.graph.nodes), 1
        )

    def test_nested_phrase_members_and_offsets(self):
        text = "das rote Buch"
        p = passage(
            text,
            [
                ("das", "der", "DET", 3, "det"),
                ("rote", "rot", "ADJ", 3, "amod"),
                ("Buch", "Buch", "NOUN", 0, "root"),
            ],
        )
        assemble(p)
        graph = p.builder.graph
        phrase = next(n for n in graph.nodes if n.get("form") == "phrase")
        self.assertEqual(phrase["label"], text)
        self.assertEqual(phrase["tokens"], [t["id"] for t in graph.tokens])
        parts = [
            p.builder.nodes[e["target"]]["label"]
            for e in graph.edges
            if e["source"] == phrase["id"] and e["predicate"] == "HAS_PART"
        ]
        self.assertEqual(parts, ["rote", "Buch"])

    def test_nominal_content_of_denial(self):
        p = passage(
            "Anna bestreitet die Räumung",
            [
                ("Anna", "Anna", "PROPN", 2, "nsubj"),
                ("bestreitet", "bestreiten", "VERB", 0, "root"),
                ("die", "der", "DET", 4, "det"),
                ("Räumung", "Räumung", "NOUN", 2, "obj"),
            ],
        )
        with patch.object(models, "classify_occurrences", return_value={"n0": "event"}):
            assemble(p)
        edge = next(e for e in p.builder.graph.edges if e["predicate"] == "CONTENT")
        nominal = p.builder.nodes[edge["target"]]
        self.assertEqual(nominal["label"], "Räumung")
        self.assertEqual(nominal["scope"]["modality"], "denied")
        self.assertEqual(
            p.builder.nodes[nominal["scope"]["attributed_to"]]["label"], "Anna"
        )

    def test_unverified_transfer_retains_predicate(self):
        p = passage(
            "Anna verkauft Ideen",
            [
                ("Anna", "Anna", "PROPN", 2, "nsubj"),
                ("verkauft", "verkaufen", "VERB", 0, "root"),
                ("Ideen", "Idee", "NOUN", 2, "obj"),
            ],
        )
        with patch.object(
            models, "classify_occurrences", side_effect=ValueError("bad record")
        ):
            assemble(p)
        self.assertEqual(p.route["stages"]["transfer_sense"]["status"], "unavailable")
        self.assertFalse(
            any(n["canonical_id"] == "SALE" for n in p.builder.graph.nodes)
        )
        self.assertTrue(
            any(
                n["label"] == "verkauft" and n["kind"] == "event"
                for n in p.builder.graph.nodes
            )
        )
        self.assertFalse(any(e["predicate"] == "SOLD" for e in p.builder.graph.edges))
