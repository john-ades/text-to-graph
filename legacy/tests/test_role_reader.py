from unittest import TestCase
from unittest.mock import patch

from text_to_graph import extract_graph, models


class RoleGrounding(TestCase):
    def test_real_source_and_projection(self):
        text = "Nora bought a map off Zoë."
        graph = extract_graph(text, language_code="en")
        stage = graph.profile["routes"][0]["stages"]["nuextract"]
        self.assertEqual(stage["accepted"], 1)
        nodes = {n["id"]: n for n in graph.nodes}
        seller = next(e for e in graph.edges if e["predicate"] == "SOLD")
        self.assertEqual(nodes[seller["source"]]["label"], "Zoë")
        self.assertEqual(nodes[seller["target"]]["label"], "map")
        self.assertTrue(
            all(text[e["start"] : e["end"]] == e["text"] for e in graph.evidence)
        )

    def test_repeated_and_reversed_names(self):
        for text, answer in [
            ("Ada bought a map off Ada.", "Ada"),
            ("Nora bought a map off Ada.", "Nora"),
        ]:
            with (
                self.subTest(text=text),
                patch.object(models, "read_roles", return_value={"SELLER": answer}),
            ):
                graph = extract_graph(text, language_code="en")
                self.assertFalse(any(e["predicate"] == "SOLD" for e in graph.edges))
                self.assertTrue(
                    any(u["kind"] == "role_candidate" for u in graph.unresolved)
                )

    def test_russian_dative_gap_preserves_negation_and_rejects_reversal(self):
        from text_to_graph.graph import Builder
        from text_to_graph.pipeline import Passage, assemble

        text = "Анна не одолжила Ивану книгу."
        doc = models.parser("ru")(text)
        # Exercise the oblique-dative analysis that the native iobj rule leaves open.
        recipient = next(
            w for w in doc.sents[0].words if text[w.start : w.end] == "Ивану"
        )
        recipient.dep, recipient.feats = "obl", "Case=Dat"
        for quote, expected in [("Анна", []), ("Ивану", ["Ивану"])]:
            with (
                self.subTest(quote=quote),
                patch.object(models, "read_roles", return_value={"BORROWER": quote}),
            ):
                builder = Builder(text)
                passage = Passage(
                    builder,
                    0,
                    text,
                    {
                        "start": 0,
                        "language": "ru",
                        "routing_status": "explicit",
                        "stages": {},
                    },
                    doc,
                )
                assemble(passage)
                borrowed = [
                    e for e in builder.graph.edges if e["predicate"] == "BORROWED"
                ]
                self.assertEqual(
                    [builder.nodes[e["source"]]["label"] for e in borrowed], expected
                )
                self.assertTrue(
                    all(e["scope"]["polarity"] == "negative" for e in borrowed)
                )
                self.assertEqual(passage.route["stages"]["nuextract"]["calls"], 1)

    def test_bound_report_content_skips_reader(self):
        with patch.object(models, "read_roles") as reader:
            graph = extract_graph(
                "Nina says that Lara lent a map to Hugo.", language_code="en"
            )
        reader.assert_not_called()
        self.assertEqual(
            graph.profile["routes"][0]["stages"]["nuextract"]["status"], "skipped"
        )
