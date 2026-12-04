import hashlib
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import penman
from penman.models.amr import model as AMR

from text_to_graph import extract_graph
from text_to_graph.graph import Segment, SemanticGraph
from text_to_graph.pipeline import ModelUnavailable, sentence_spans
from text_to_graph.server import app
from text_to_graph.setup import FILES, install, model_dir


class NativeGraphTests(unittest.TestCase):
    def test_native_round_trip(self):
        notation = (
            "(t / tire-03 :ARG0 (y / you) :ARG1 (w / watch-01 :ARG0 y) "
            ':polarity - :value "s1.y" :quant 1.20 :mode interrogative)'
        )
        graph = SemanticGraph.from_penman(notation, "s1")
        self.assertEqual(graph.root, "s1.t")
        self.assertEqual(
            [e.target for e in graph.edges if e.role == ":ARG0"], ["s1.y", "s1.y"]
        )
        native = penman.decode(notation, model=AMR)
        restored = penman.decode(graph.to_penman(), model=AMR)
        self.assertEqual(
            (native.top, Counter(native.triples)),
            (restored.top, Counter(restored.triples)),
        )

    def test_lexical_role_and_inverse_argument(self):
        graph = SemanticGraph.from_penman(
            "(w / whole :consist-of (p / part :ARG1-of (m / make-01)))", "s1"
        )
        self.assertEqual(
            [(e.source, e.role, e.target) for e in graph.edges],
            [("s1.w", ":consist-of", "s1.p"), ("s1.m", ":ARG1", "s1.p")],
        )

    def test_archived_native_graphs(self):
        saved = Path(__file__).resolve().parents[1] / "evaluation/specialists/amr.jsonl"
        if not saved.exists():
            self.skipTest("specialist evaluation archive is unavailable")
        for line in saved.read_text().splitlines():
            row = json.loads(line)
            for i, notation in enumerate(row["graph"].split("\n\n")):
                with self.subTest(document=row["id"], segment=i):
                    graph = penman.decode(notation, model=AMR)
                    rebuilt = penman.decode(
                        SemanticGraph.from_penman(notation, f"s{i}").to_penman(),
                        model=AMR,
                    )
                    self.assertEqual(graph.top, rebuilt.top)
                    self.assertEqual(Counter(graph.triples), Counter(rebuilt.triples))

    def test_reject_undefined_concept(self):
        with self.assertRaises(ValueError):
            SemanticGraph.from_penman("(x :mode imperative)", "s1")

    def test_source_spans_and_separate_references(self):
        text = "  Dr. Renée went\r\nhome.\r\n\t\r\n  Go! Go!\n"
        slices = ["Dr. Renée went\r\nhome.", "Go!", "Go!"]
        native = "(z0 / go-02)"

        def parse(raw, ident, start, end):
            self.assertEqual(raw, text[start:end])
            return Segment(
                ident, start, end, "ok", SemanticGraph.from_penman(native, ident)
            )

        with patch("text_to_graph.pipeline.parse_sentence", side_effect=parse):
            result = extract_graph(text)
        self.assertEqual(result.source.text(), text)
        self.assertEqual(
            result.source.sha256, hashlib.sha256(text.encode()).hexdigest()
        )
        self.assertEqual([text[s.start : s.end] for s in result.segments], slices)
        self.assertEqual(
            [s.graph.root for s in result.segments], ["s1.z0", "s2.z0", "s3.z0"]
        )
        self.assertEqual(result.status, "complete")

    def test_all_non_whitespace_is_covered(self):
        for text in (
            "😀 Hi. Hi.",
            "“What's that?”\nShe ran.",
            "x\r\n\r\ny",
            "⟨\t…???‽\u200b",
            "111.    111.\n\n111.",
            "a! a! a!",
        ):
            slices = [text[a:b] for a, b in sentence_spans(text)]
            self.assertEqual("".join("".join(slices).split()), "".join(text.split()))

    def test_empty_and_language_contract(self):
        self.assertEqual(extract_graph(" \t\r\n").status, "empty")
        with self.assertRaisesRegex(ValueError, "English"):
            extract_graph("Bonjour.", language_code="fr")


class DecoderTests(unittest.TestCase):
    def test_decoder_states_and_limits(self):
        import torch

        native = penman.decode("(x / approve-01)")
        for state, encoder_tokens, output_length, expected in (
            ("OK", 10, 5, "ok"),
            ("FIXED", 10, 5, "repaired"),
            ("BACKOFF", 10, 5, "backoff"),
            ("OK", 1022, 5, "input_limit"),
            ("OK", 1021, 1024, "output_limit"),
            ("OK", 10, 0, "invalid"),
        ):
            with self.subTest(expected=expected):
                tok = Mock(
                    bos_token_id=0,
                    amr_bos_token_id=7,
                    amr_eos_token_id=9,
                    mask_token_id=2,
                )
                tok.encode.return_value = [1] * encoder_tokens
                tok.decode_amr.return_value = native, SimpleNamespace(name=state), None
                model = Mock(
                    config=SimpleNamespace(max_position_embeddings=1024), device="cpu"
                )
                model.generate.return_value = torch.zeros(
                    (1, output_length), dtype=torch.long
                )
                if output_length:
                    model.generate.return_value[0, -1] = 9
                with patch(
                    "text_to_graph.pipeline._load_model", return_value=(tok, model)
                ):
                    doc = extract_graph("Yes.")
                self.assertEqual(doc.segments[0].status, expected)
                self.assertEqual(
                    doc.status, "complete" if expected == "ok" else "partial"
                )
                self.assertEqual(
                    doc.segments[0].graph is not None, expected in ("repaired", "ok")
                )
                if expected == "input_limit":
                    model.generate.assert_not_called()
                if expected in ("input_limit", "output_limit", "invalid"):
                    tok.decode_amr.assert_not_called()


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def test_batch_order_and_validation(self):
        batch = [
            {"text": ""},
            {"text": "X", "language": "fr"},
            {"text": "X", "format": "csv"},
            {"text": "\n"},
        ]
        res = await self.client.post("/v2/graph/batch", json={"documents": batch})
        self.assertEqual(res.status_code, 200)
        rows = res.json()["results"]
        self.assertEqual([r["index"] for r in rows], list(range(4)))
        self.assertEqual(
            [r["error"]["code"] for r in rows[1:3]], ["invalid_document"] * 2
        )
        self.assertEqual(rows[3]["graph"], extract_graph("\n").to_dict())
        for invalid in ([{"text": "X"}] * 33, []):
            self.assertEqual(
                (
                    await self.client.post(
                        "/v2/graph/batch", json={"documents": invalid}
                    )
                ).status_code,
                422,
            )
        self.assertEqual(
            (await self.client.post("/v2/graph", json=batch[1])).status_code, 422
        )

    async def test_missing_model(self):
        with patch(
            "text_to_graph.pipeline._load_model",
            side_effect=ModelUnavailable("missing"),
        ):
            res = await self.client.post("/v2/graph", json={"text": "Yes."})
            self.assertEqual(res.status_code, 503)
            res = await self.client.post(
                "/v2/graph/batch", json={"documents": [{"text": "Yes."}, {"text": ""}]}
            )
            self.assertEqual(
                res.json()["results"][0]["error"]["code"], "model_unavailable"
            )
            self.assertEqual(res.json()["results"][1]["graph"]["status"], "empty")


class SetupTests(unittest.TestCase):
    def test_download_recovers_from_a_corrupt_cached_blob(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stale, fresh = root / "stale", root / "fresh"
            stale.write_bytes(b"bad")
            fresh.write_bytes(b"ok")
            files = {"weights": hashlib.sha256(b"ok").hexdigest()}
            with (
                patch.dict(os.environ, {"TEXT_TO_GRAPH_MODEL_DIR": temp}),
                patch("text_to_graph.setup.FILES", files),
                patch(
                    "huggingface_hub.hf_hub_download", side_effect=[stale, fresh]
                ) as download,
            ):
                dest = install()
                self.assertEqual((dest / "weights").read_bytes(), b"ok")
                self.assertEqual(
                    [call.kwargs["force_download"] for call in download.call_args_list],
                    [False, True],
                )

    def test_failed_install_can_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            (source / "a").write_bytes(b"a")
            (source / "b").write_bytes(b"wrong")
            files = {s: hashlib.sha256(s.encode()).hexdigest() for s in ("a", "b")}
            with (
                patch.dict(os.environ, {"TEXT_TO_GRAPH_MODEL_DIR": temp}),
                patch("text_to_graph.setup.FILES", files),
            ):
                with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                    install(source)
                self.assertFalse((model_dir() / "b").exists())
                (source / "b").write_bytes(b"b")
                dest = install(source)
                self.assertEqual((dest / "b").read_bytes(), b"b")


@unittest.skipUnless(
    all((model_dir() / f).is_file() for f in FILES),
    "install AMRBART to run real inference",
)
class LiveModelTests(unittest.TestCase):
    def test_focus_and_shared_watcher(self):
        for word in ("also", "only"):
            doc = extract_graph(
                f"We {word} discuss aspects of the contact situation of the Eegimaa language."
            )
            self.assertEqual(doc.status, "complete")
            graph = doc.segments[0].graph
            concepts = {n.id: n.concept for n in graph.nodes}
            self.assertEqual(concepts[graph.root], "discuss-01")
            self.assertIn(
                (graph.root, ":mod", word),
                [(e.source, e.role, concepts[e.target]) for e in graph.edges],
            )
            roles = {
                (concepts[e.source], e.role, concepts[e.target]) for e in graph.edges
            }
            self.assertTrue(
                {
                    ("discuss-01", ":ARG1", "aspect"),
                    ("aspect", ":topic", "situation"),
                    ("situation", ":mod", "contact-01"),
                    ("situation", ":mod", "language"),
                    ("language", ":name", "name"),
                }
                <= roles
            )
            self.assertIn(
                ("name", ":op1", '"Eegimaa"'),
                [(concepts[a.source], a.role, a.value) for a in graph.attributes],
            )
        graph = extract_graph("You never get tired of watching them.").segments[0].graph
        concepts = {n.id: n.concept for n in graph.nodes}
        you = next(n.id for n in graph.nodes if n.concept == "you")
        self.assertEqual(
            {
                concepts[e.source]
                for e in graph.edges
                if e.target == you and e.role == ":ARG0"
            },
            {"tire-03", "watch-01"},
        )
        self.assertIn(
            (graph.root, ":polarity", "-"),
            [(a.source, a.role, a.value) for a in graph.attributes],
        )

    def test_time_and_cause(self):
        for connective, expected in (
            ("when", {("crack-02", ":time", "cool-01")}),
            (
                "because",
                {("cause-01", ":ARG0", "cool-01"), ("cause-01", ":ARG1", "crack-02")},
            ),
        ):
            doc = extract_graph(f"The glaze cracked {connective} the kiln cooled.")
            self.assertEqual(doc.status, "complete")
            graph = doc.segments[0].graph
            concepts = {n.id: n.concept for n in graph.nodes}
            self.assertTrue(
                expected
                <= {
                    (concepts[e.source], e.role, concepts[e.target])
                    for e in graph.edges
                }
            )
