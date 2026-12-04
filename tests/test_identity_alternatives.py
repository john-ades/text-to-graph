import os
import unittest
from uuid import uuid4

from text_to_graph.graph import Segment, SemanticGraph
from text_to_graph.ingestion import ingest_passage
from text_to_graph.store import Store, configured_store


def country(text, ident, start, end):
    graph = SemanticGraph.from_penman(
        '(c / country :wiki "United_Kingdom" :name (n / name :op1 "United" :op2 "Kingdom"))',
        ident,
    )
    return Segment(ident, start, end, "ok", graph)


@unittest.skipUnless(os.getenv("TTG_TEST_NEO4J") == "1", "uses isolated Neo4j")
class AlternativeWriterTests(unittest.TestCase):
    def setUp(self):
        cfg = configured_store()
        self.store = Store(cfg.driver, cfg.database)
        self.store.resolver_version = 5
        self.store.v5_policy = "alternatives"
        self.col = "eval-readings-" + uuid4().hex

    def write(self, source, text, parser=country, **kwargs):
        return ingest_passage(
            self.store,
            text,
            source,
            0,
            self.col,
            parser=parser,
            coref=False,
            dense=False,
            **kwargs,
        )["delta_ids"]

    def read(self, did, cut=None):
        with self.store.session() as session:
            return session.execute_read(self.store.read, did, cut)

    def test_country_evidence_across_sources_and_retry(self):
        (a,) = self.write("guide", "😀 The United Kingdom is an island country.")
        (b,) = self.write("news", "She returned to the United Kingdom.")
        m = next(
            m for m in self.read(b)["mentions"] if m["surface"] == "United Kingdom"
        )
        check = m["decisions"][0]["verification"]
        self.assertEqual(check["scope"], "cross_source")
        w = check["witness"]
        self.assertEqual(self.read(a)["text"][w["start"] : w["end"]], "United Kingdom")
        self.assertEqual(check["target"]["delta"], b)
        self.assertIsNone(self.read(b, 1))
        self.store.v5_policy = "baseline"
        self.assertEqual(self.write("news", "She returned to the United Kingdom."), [b])
        self.assertEqual(self.read(b)["resolver_policy"], "alternatives")

    def test_partial_passage_pins_policy(self):
        text = "United Kingdom. United Kingdom."

        def fail(t, k, a, b):
            if k == "s2":
                raise RuntimeError("interrupt")
            return country(t, k, a, b)

        with self.assertRaisesRegex(RuntimeError, "interrupt"):
            self.write("one", text, fail, spans=[(0, 15), (16, len(text))])
        self.store.v5_policy = "baseline"
        results = self.write("one", text, spans=[(0, 15), (16, len(text))])
        self.assertEqual(
            [self.read(i)["resolver_policy"] for i in results], ["alternatives"] * 2
        )

    def test_legacy_country_witness(self):
        self.store.v5_policy = "baseline"
        (a,) = self.write("a", "It rained in the United Kingdom.")
        self.store.v5_policy = "alternatives"
        (b,) = self.write("b", "She flew to the United Kingdom.")
        m = next(
            m for m in self.read(b)["mentions"] if m["surface"] == "United Kingdom"
        )
        self.assertEqual(m["decisions"][0]["verification"]["witness"]["delta"], a)
        self.assertEqual(m["decisions"][0]["action"], "link")

    def test_conflicting_scoped_names_remain_separate(self):
        def parse(text, ident, a, b):
            graph = SemanticGraph.from_penman(
                '(p / person :name (n / name :op1 "Ada" :op2 "Cole"))', ident
            )
            return Segment(ident, a, b, "ok", graph)

        text = "Ada Cole [staff:A1] arrived. Ada Cole [staff:B2] arrived. Ada Cole returned."
        spans = [(0, 28), (29, 57), (58, len(text))]
        ids = self.write("roster", text, parser=parse, spans=spans)
        names = [
            next(
                m
                for m in self.read(i)["mentions"]
                if m["surface"] == "Ada Cole" and not m.get("primary_id")
            )
            for i in ids
        ]
        first, second, unresolved = [m["decisions"][0] for m in names]
        self.assertNotEqual(first["entity"], second["entity"])
        self.assertEqual(unresolved["action"], "defer")
        self.assertEqual(
            set(unresolved["verification"]["rival_entities"]),
            {first["entity"], second["entity"]},
        )

    def test_country_without_wiki_and_local_only_ablation(self):
        def parse(text, ident, a, b):
            graph = SemanticGraph.from_penman(
                '(c / country :name (n / name :op1 "United" :op2 "Kingdom"))', ident
            )
            return Segment(ident, a, b, "ok", graph)

        for allow in (False, True):
            self.store.cross_source_readings = allow
            self.col = "eval-readings-" + uuid4().hex
            self.write("map", "The United Kingdom is in Europe.", parser=parse)
            (latest,) = self.write(
                "diary", "They moved to the United Kingdom.", parser=parse
            )
            primary = next(
                m
                for m in self.read(latest)["mentions"]
                if m["surface"] == "United Kingdom"
            )
            self.assertEqual(primary["decisions"][0]["action"] == "link", allow)

    def test_concurrent_scoped_links_keep_the_actual_tagged_witness(self):
        from concurrent.futures import ThreadPoolExecutor

        def parse(text, ident, a, b):
            name = text.split()[0]
            graph = SemanticGraph.from_penman(
                f'(p / person :name (n / name :op1 "{name}"))', ident
            )
            return Segment(ident, a, b, "ok", graph)

        def tagged(name):
            (did,) = self.write(name, f"{name} [staff:Q1] arrived.", parser=parse)
            return next(
                m for m in self.read(did)["mentions"] if m.get("identifier") == "Q1"
            )["decisions"][0]

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(tagged, ("Renée", "Nora"))
        self.assertCountEqual([first["action"], second["action"]], ["create", "link"])
        self.assertEqual(first["entity"], second["entity"])
        link = next(d for d in (first, second) if d["action"] == "link")
        self.assertEqual(link["verification"]["reason"], "scoped identifier")


class ReadingEvidenceTests(unittest.TestCase):
    def test_wrong_wiki_and_incidental_context_cannot_prove_identity(self):
        from text_to_graph.interpretations import Reading, proof

        alice = Reading("name", "alice paris", "person", 0, 11, wiki="paris hilton")
        paris = Reading("name", "paris hilton", "person", 0, 12, wiki="paris hilton")
        self.assertIsNone(proof(alice, paris, False, {"press", "release"}))
        self.assertIsNone(proof(alice, alice, False, {"press", "release"}))
        from dataclasses import replace

        attested = replace(alice, facts=("repair telescope",))
        self.assertIsNotNone(proof(attested, attested, False, {"repair", "telescope"}))

    def test_explicit_month_includes_year_and_granularity(self):
        from text_to_graph.interpretations import Reading, proof

        first = Reading("calendar-month", "2015-05", "date", 0, 3)
        later = Reading("calendar-month", "2016-05", "date", 0, 3)
        day = Reading("calendar-day", "2015-05-07", "date", 0, 11)
        self.assertIsNone(proof(first, later, False, set()))
        self.assertIsNone(proof(first, day, False, set()))
        self.assertIsNotNone(proof(day, day, False, set()))

    def test_nested_institution_fragment_and_named_religion(self):
        from text_to_graph.grounding import english
        from text_to_graph.identity import Mention
        from text_to_graph.interpretations import describe

        for text, piece, form, blocked in (
            ("The Rock and Roll Hall of Fame opened.", "Fame", None, True),
            (
                "The Church of Scientology issued a statement.",
                "Scientology",
                "named complement",
                False,
            ),
        ):
            doc = english()(text)
            start = text.index(piece)
            end = start + len(piece)
            mention = Mention(None, start, end, piece, "proper-name", True, True, text)
            readings, embedded = describe(
                mention, doc, {}, [(4, end, text[4:end], "organization")]
            )
            self.assertEqual(embedded, blocked)
            self.assertEqual([r.form for r in readings], [form] if form else [])

    def test_modifiers_and_titles_constrain_readings(self):
        from text_to_graph.grounding import english
        from text_to_graph.identity import Mention
        from text_to_graph.interpretations import describe

        cases = (
            ("They wrote about Classical Greece.", "Greece", "country", "name"),
            (
                'She played Eve in "Adam vs. Eve".',
                "Adam vs. Eve",
                "broadcast-program",
                "person-part",
            ),
            (
                "She made the All-Silver Trophy team.",
                "the All-Silver Trophy team",
                "team",
                "definite description",
            ),
        )
        for text, surface, kind, forbidden in cases:
            with self.subTest(surface=surface):
                doc = english()(text)
                a = text.index(surface)
                named = kind != "team"
                m = Mention("n", a, a + len(surface), surface, kind, named, False, text)
                native = {"n": (kind, surface, "")} if named else {}
                readings, _ = describe(m, doc, native, [])
                self.assertNotIn(forbidden, {r.form for r in readings})

    def test_pending_rivals_need_their_own_unanimous_named_evidence(self):
        import json
        from dataclasses import asdict

        from text_to_graph.identity import Mention
        from text_to_graph.interpretations import Reading
        from text_to_graph.verification import corroborated_pronoun

        def witness(mid, delta, surface, form, entity):
            return {
                "mention": mid,
                "delta": delta,
                "surface": surface,
                "kind": "she" if not entity else "person",
                "source": "story",
                "start": 1,
                "end": 1 + len(surface),
                "entity": entity,
                "readings": json.dumps(
                    [asdict(Reading(form, surface, "person", 0, len(surface)))]
                )
                if form
                else "[]",
            }

        rows = [
            witness("a", "d1", "Lena Ortiz", "name", "L"),
            witness("b", "d2", "Ortiz", "contextual surname", "L"),
            witness("r", "d3", "She", None, None),
        ]

        class History:
            def __init__(self, options):
                self.options = options

            def run(self, *args, **kwargs):
                return self

            def data(self):
                return [{"id": "r", "state": "pending", "entities": self.options}]

        target = Mention(None, 0, 3, "She", "she", False, False, "")
        args = (
            target,
            "L",
            {"verdict": "insufficient"},
            rows,
            {"a", "b", "r"},
            {"a": 3, "b": 4, "r": 6},
            "story",
        )
        self.assertIsNone(corroborated_pronoun(History(["L", "R"]), *args))
        self.assertIsNone(corroborated_pronoun(History([]), *args))
        v = corroborated_pronoun(History(["L"]), *args)
        self.assertEqual(
            (v["witness"]["mention"], v["margin"], v["corroborated_rivals"]),
            ("b", -2, ["r"]),
        )

    def test_occupational_phrases_belong_to_the_named_persons_clause(self):
        from text_to_graph.grounding import english
        from text_to_graph.interpretations import identifying_facts

        def facts(text):
            doc = english()(text)
            start = text.index("Rina Cole")
            end = start + len("Rina Cole")
            return set(identifying_facts(doc.char_span(start, end).root, start, end))

        old = facts("Rina Cole repairs antique clocks at a shop.")
        current = facts("The antique clock was restored by Rina Cole.")
        unrelated = facts("Rina Cole arrived. A visitor carried an antique clock.")
        self.assertIn("phrase antique clock", old & current)
        self.assertNotIn("phrase antique clock", unrelated)
        self.assertNotIn("phrase cole rina", old | current)
