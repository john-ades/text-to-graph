import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from text_to_graph import extract_graph, lexicon, models, senses
from text_to_graph.graph import Builder
from text_to_graph.native import NativeParser, Sentence, Word
from text_to_graph.pipeline import Passage, assemble, resolve_alternate
from text_to_graph.quotation import boundaries, resolve_quotes
from text_to_graph.role_reader import RoleReader
from text_to_graph.routing import retain_agreement
from text_to_graph.transfers import literal


class FactualTests(unittest.TestCase):
    def test_quotes_preserve_nested_speaker_and_narration(self):
        text = "P said, “A asked, «B left?» C stayed.” D returned."
        builder = Builder(text)

        def node(word, kind, canonical=None):
            start = text.index(word)
            span = builder.span(start, start + len(word), "en")
            return builder.node(
                kind,
                span,
                canonical,
                scope={"polarity": "positive", "modality": "asserted"},
            )

        p, a = node("P", "entity"), node("A", "entity")
        report, ask = node("said", "event", "REPORT"), node("asked", "event", "ASK")
        left, stayed, returned = [
            node(w, "event") for w in ("left", "stayed", "returned")
        ]
        for src, target in ((report, p), (ask, a)):
            builder.edge(src, "SPEAKER", target, builder.nodes[target]["evidence"])
        resolve_quotes(builder)
        self.assertEqual(builder.nodes[left]["scope"]["attributed_to"], a)
        self.assertEqual(builder.nodes[left]["scope"]["modality"], "questioned")
        self.assertEqual(builder.nodes[stayed]["scope"]["attributed_to"], p)
        self.assertNotIn("reported_by", builder.nodes[returned]["scope"])
        self.assertEqual(len(boundaries("„c’est vrai“")), 1)

    def test_disputed_answer_keeps_the_shared_role(self):
        def reading(actor):
            b = Builder("A lent X to B")
            event = b.node(
                "event",
                b.span(2, 6, "en"),
                "LOAN",
                scope={"polarity": "positive", "modality": "asserted"},
            )
            x = b.node("entity", b.span(7, 8, "en"))
            a = b.node("entity", b.span(actor, actor + 1, "en"))
            b.edge(event, "ITEM", x, b.nodes[x]["evidence"])
            b.edge(event, "LENDER", a, b.nodes[a]["evidence"])
            return b

        chosen = reading(0)
        route = {"start": 0, "end": 13}
        retain_agreement(chosen, reading(12), route)
        self.assertEqual([e["predicate"] for e in chosen.graph.edges], ["ITEM"])
        self.assertEqual(route["routing_decision"], "inconclusive")
        self.assertTrue(chosen.graph.unresolved)

    def test_control_preserves_local_object_and_scope(self):
        text = "Lin was hired to inspect the rotor."
        b = Builder(text)
        p = Passage(
            b,
            0,
            text,
            {"language": "en", "start": 0, "routing_status": "explicit", "stages": {}},
            models.parser("en")(text),
        )
        with patch.object(
            models,
            "classify_occurrences",
            side_effect=lambda t, c, *args: dict.fromkeys(c, "unclear"),
        ):
            assemble(p)
        event = next(
            n
            for n in b.nodes.values()
            if n["kind"] == "event" and n["label"] == "inspect"
        )
        roles = {
            e["predicate"]: b.nodes[e["target"]]["label"]
            for e in b.graph.edges
            if e["source"] == event["id"]
        }
        self.assertEqual(roles, {"SUBJECT": "Lin", "OBJECT": "rotor"})
        self.assertEqual(event["scope"]["modality"], "embedded")

    def test_tentative_alternate_inherits_word_senses(self):
        route = {
            "language": "da",
            "start": 0,
            "stages": {},
            "routing_status": "tentative",
            "alternate": {"lang": "no", "score": 0.3},
        }

        def parse(_lang, passages, **_options):
            passages[0].doc = object()

        for enabled in (False, True):
            p = Passage(
                Builder("text"),
                0,
                "text",
                route.copy(),
                doc=object(),
                word_senses=enabled,
            )
            with (
                patch("text_to_graph.pipeline.parse_group", side_effect=parse),
                patch("text_to_graph.routing.evidence", return_value=2),
            ):
                resolve_alternate(p)
            self.assertEqual(p.compare.word_senses, enabled)

    def test_fast_news_roles_time_and_attribution(self):
        cases = json.loads(
            (Path(__file__).parents[1] / "evaluation/patches/stories.json").read_text()
        )

        def graph_for(lang, phrase):
            text = next(
                c["text"] for c in cases if c["lang"] == lang and phrase in c["text"]
            )
            graph = extract_graph(text, language_code=lang)
            self.assertEqual(
                graph.profile["routes"][0]["stages"]["lexical_senses"]["calls"], 0
            )
            nodes = {n["id"]: n for n in graph.nodes}
            events = {n["label"]: n for n in nodes.values() if n["kind"] == "event"}
            roles = {
                (
                    nodes[e["source"]]["label"],
                    e["predicate"],
                    nodes[e["target"]]["label"],
                )
                for e in graph.edges
            }
            return nodes, events, roles

        _, events, roles = graph_for("en", "Penske")
        self.assertIn(("purchase", "SUBJECT", "Penske Automotive Group"), roles)
        self.assertIn(("purchase", "OBJECT", "Saturn Corporation"), roles)
        self.assertEqual(events["purchase"]["scope"]["modality"], "embedded")
        self.assertIsNone(events["purchase"].get("sense_id"))

        _, events, roles = graph_for("it", "Penske")
        self.assertIn(("annunciato", "TIME", "venerdì"), roles)
        self.assertIn(("annunciato", "CONTENT", "selezionata"), roles)
        self.assertNotIn("venerdì", events)

        nodes, events, _ = graph_for("en", "been inspired")
        for label in ("inspired", "bring"):
            scope = events[label]["scope"]
            self.assertEqual(
                nodes[scope["attributed_to"]]["label"], "Apple CEO Steve Jobs"
            )
            self.assertEqual(nodes[scope["reported_by"]]["label"], "saying")

    def test_sense_answers_must_belong_to_the_occurrence(self):
        text = "Regen fällt"
        b = Builder(text)
        word = Word(1, 0, "root", "VERB", "fallen", 6, 11)
        doc = NativeParser(lambda _: [Sentence(0, text, [word])], "fixture")(text)
        p = Passage(b, 0, text, {"language": "de", "start": 0, "stages": {}}, doc)
        event = b.node(
            "event",
            b.span(6, 11, "de"),
            scope={"polarity": "unknown", "modality": "unknown"},
        )
        with (
            patch.object(lexicon, "asset_path", return_value=Path(__file__)),
            patch.object(
                lexicon,
                "lookup",
                return_value=(("i1", "fall from above", "verb.motion"),),
            ),
            patch.object(
                models, "classify_occurrences", side_effect=[{"w0": "B"}, {"w0": "A"}]
            ),
        ):
            senses.assign(p, RoleReader(p))
            self.assertNotIn("sense_id", b.nodes[event])
            senses.assign(p, RoleReader(p))
            self.assertEqual(b.nodes[event]["sense_id"], "ili:i1")
            self.assertIsNone(b.nodes[event]["canonical_id"])

    def test_figurative_sale_is_withheld_in_both_modes(self):
        for enabled in (False, True):
            with self.subTest(word_senses=enabled):
                graph = extract_graph(
                    "Anna vende illusioni.", language_code="it", word_senses=enabled
                )
                self.assertGreater(
                    graph.profile["routes"][0]["stages"]["transfer_sense"]["calls"], 0
                )
                self.assertFalse(any(n["canonical_id"] == "SALE" for n in graph.nodes))
                self.assertFalse(
                    any(e["predicate"] in {"SOLD", "BOUGHT"} for e in graph.edges)
                )

    def test_transfer_decision_is_shared_only_for_the_same_source_occurrence(self):
        text = "A sold the idea."
        reader = RoleReader(
            Passage(Builder(text + text), 0, text + text, {"stages": {}})
        )
        with patch.object(
            models,
            "classify_occurrences",
            side_effect=[{"sense": "other"}, {"sense": "sale_for_payment"}],
        ) as infer:
            self.assertFalse(literal(reader, "SALE", text, 2, 6, "idea", offset=0))
            self.assertFalse(literal(reader, "SALE", text, 2, 6, "idea", offset=0))
            self.assertTrue(
                literal(reader, "SALE", text, 2, 6, "idea", offset=len(text))
            )
            self.assertEqual(infer.call_count, 2)

    def test_missing_index_does_not_download(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(lexicon, "asset_path", return_value=Path(temp) / "absent"),
        ):
            self.assertEqual(lexicon.lookup("en", "purchase", "v"), ())


if __name__ == "__main__":
    unittest.main()
