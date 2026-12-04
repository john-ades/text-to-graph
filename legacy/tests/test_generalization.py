import unittest
from unittest.mock import patch

from text_to_graph.discourse import passages, split_routes
from text_to_graph.enrichment import Reading, enrich_graph, merge
from text_to_graph.graph import Builder
from text_to_graph.output import present


class GeneralizationTests(unittest.TestCase):
    def test_document_boundaries_and_section_headings(self):
        text = "ACT TWO\nADA: I speak. [Aside] I whisper.\nBEN: I listen."
        regions = [
            (text[a:z].strip(), text[slice(*s)] if s else None, d)
            for a, z, s, d in passages(text)
            if text[a:z].strip()
        ]
        self.assertEqual(
            regions,
            [
                ("I speak.", "ADA", False),
                ("[Aside]", None, True),
                ("I whisper.", "ADA", False),
                ("I listen.", "BEN", False),
            ],
        )
        cut = text.index("whisper")
        routed = list(split_routes(text, [(0, cut, "en"), (cut, len(text), "en")]))
        self.assertFalse(any(a < cut < z for a, z, *_ in routed))

    def test_optional_failure_preserves_native_output(self):
        b = Builder("wax")
        b.node("entity", b.span(0, 3, "en"))
        before = present(b.graph)
        with patch(
            "text_to_graph.graphiti_runtime.local_client",
            side_effect=RuntimeError("offline"),
        ):
            enrich_graph(b)
        result = present(b.graph)
        self.assertEqual(result.nodes, before.nodes)
        self.assertEqual(result.enrichment["status"], "unavailable")

    def test_merge_checks_argument_direction_and_scope(self):
        b = Builder("Mia tuned bells.")
        for i, (a, z, pos, dep, head) in enumerate(
            [
                (0, 3, "PROPN", "nsubj", "t1"),
                (4, 9, "VERB", "root", None),
                (10, 15, "NOUN", "obj", "t1"),
            ]
        ):
            s = b.span(a, z, "en")
            b.graph.tokens.append(
                {
                    "id": f"t{i}",
                    "evidence": s,
                    "pos": pos,
                    "dependency": dep,
                    "head": head,
                    "lemma": b.text[a:z],
                    "features": "VerbForm=Fin",
                }
            )
        reading = Reading(
            fact_index=0,
            trigger="tuned",
            subject="bells",
            object="Mia",
            speaker="",
            status="asserted",
        )
        self.assertFalse(merge(b, 0, b.text, reading, "graphiti"))
        reading.subject, reading.object = "Mia", "bells"
        self.assertTrue(merge(b, 0, b.text, reading, "graphiti"))
        self.assertFalse(merge(b, 0, b.text, reading, "graphiti"))
        graph = present(b.graph, grounded=True)
        self.assertEqual(len([n for n in graph.nodes if n["kind"] == "event"]), 1)
        self.assertEqual({e["predicate"] for e in graph.edges}, {"SUBJECT", "OBJECT"})
        self.assertTrue(all(e["reader"] == "graphiti" for e in graph.edges))
        self.assertEqual(present(b.graph).edges, [])

    def test_clause_scope_survives_projection(self):
        from text_to_graph.clause_rules import ClauseSyntax
        from text_to_graph.native import Word
        from text_to_graph.quotation import sync_projections

        for cue, field, expected in [
            ("must", "modal_force", "obligation"),
            ("might", "modal_force", "possibility"),
            ("will", "time_reference", "future"),
        ]:
            text = f"Ada {cue} lend it."
            b = Builder(text)
            i = text.index("lend")
            verb = Word(3, 0, "root", "VERB", "lend", i, i + 4, "VerbForm=Inf")
            words = [
                Word(1, 3, "nsubj", "PROPN", "Ada", 0, 3),
                Word(2, 3, "aux", "AUX", cue, 4, 4 + len(cue)),
                verb,
            ]
            a = b.span(0, 3, "en")
            t = b.span(i, i + 4, "en")
            end = b.span(i + 5, i + 7, "en")
            e = b.node(
                "event",
                t,
                "LOAN",
                scope={"polarity": "positive", "modality": "asserted"},
            )
            b.edge(
                b.node("entity", a),
                "LENT",
                b.node("entity", end),
                [a, t, end],
                source_event=e,
            )
            ClauseSyntax(words, text, "en").resolve(b, {3: e}, text, {})
            sync_projections(b)
            self.assertEqual(b.graph.edges[0]["scope"][field], expected)
            self.assertEqual(b.graph.edges[0]["scope"]["modality"], "prospective")
            self.assertIn(b.span(4, 4 + len(cue), "en"), b.nodes[e]["evidence"])

    def test_plain_instructions_do_not_create_stage_or_speaker(self):
        text = "Enter your name.\nAct now"
        self.assertEqual(list(passages(text)), [(0, len(text), None, False)])

    def test_contextual_frame_participants(self):
        from types import SimpleNamespace

        from text_to_graph.semantics import contextual_arguments

        def noun(lemma, entity=""):
            return SimpleNamespace(lemma_=lemma, pos_="NOUN", ent_type_=entity)

        self.assertFalse(
            contextual_arguments("BEFORE", noun("Nora", "PERSON"), noun("river"), False)
        )
        self.assertFalse(contextual_arguments("AWARD", noun("battle"), None, True))
        self.assertTrue(
            contextual_arguments("AWARD", noun("translation"), noun("prize"), False)
        )
        with patch(
            "text_to_graph.lexicon.lookup",
            return_value=(("i1", "an event", "noun.event"),),
        ):
            self.assertTrue(
                contextual_arguments("BEFORE", noun("outage"), noun("storm"), False)
            )

    def test_frame_readings_through_public_extractor(self):
        from text_to_graph import extract_graph

        for text, trigger, expected in [
            ("The outage followed the storm.", "followed", "BEFORE"),
            ("Nora followed the river.", "followed", None),
            ("The battle was lost and won.", "won", None),
            ("The artist won the prize.", "won", "AWARD"),
        ]:
            with self.subTest(text=text):
                graph = present(extract_graph(text, language_code="en"), grounded=True)
                events = [
                    n
                    for n in graph.nodes
                    if n["label"] == trigger and n["kind"] == "event"
                ]
                self.assertEqual([n["canonical_id"] for n in events], [expected])
                if expected is None:
                    self.assertFalse(
                        any(
                            e["predicate"]
                            in {"WON", "PRIZE", "BEFORE", "EARLIER", "LATER"}
                            for e in graph.edges
                        )
                    )
