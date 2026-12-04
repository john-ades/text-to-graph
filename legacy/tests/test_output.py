import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from test_cache_api import api

from text_to_graph.graph import Builder, DocumentGraph
from text_to_graph.output import present


def example():
    b = Builder("Ada might sell 茶 if it rains. Ada waits.")
    ada = b.node("entity", b.span(0, 3, "en"))
    other = b.node("entity", b.span(30, 33, "en"))
    tea = b.node("value", b.span(15, 16, "en"))
    rain = b.node("event", b.span(23, 28, "en"))
    scope = {"polarity": "negative", "modality": "prospective", "condition": rain}
    sale = b.node("event", b.span(10, 14, "en"), "SALE", scope=scope)
    word = b.node("mention", b.span(15, 16, "en"), mapping_status="mapped")
    pronoun = b.node("entity", b.span(20, 22, "en"), reference_status="unresolved")
    unclear = b.node("entity", b.span(17, 19, "en"))
    b.graph.unresolved.extend(
        [
            {"kind": "identity", "mention": unclear, "candidates": [ada, other]},
            {"kind": "open_role", "event": sale, "role": "BUYER"},
        ]
    )
    b.edge(word, "MENTION_OF", tea, [])
    b.edge(sale, "CONDITION", rain, [])
    b.edge(sale, "SELLER", ada, [])
    b.edge(sale, "GOODS", tea, [])
    b.edge(sale, "BENEFICIARY", pronoun, [])
    b.edge(ada, "SOLD", tea, [], scope=scope, source_event=sale)
    b.edge(ada, "SUPPLIED", tea, [])
    b.edge(ada, "DISPUTED", tea, [], source_event=rain)
    return b.graph


def post(port, endpoint, body):
    return urlopen(
        Request(
            f"http://127.0.0.1:{port}/v1/{endpoint}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        ),
        timeout=10,
    )


class OutputTests(unittest.TestCase):
    def test_compact_graph_filters_references_and_preserves_scope(self):
        graph = example()
        original = graph.to_dict()
        compact = present(graph, verbose=False, pretty_print=False)
        self.assertCountEqual(
            [n["label"] for n in compact.nodes], ["Ada", "Ada", "sell", "茶"]
        )
        self.assertCountEqual(
            [e["predicate"] for e in compact.edges],
            ["GOODS", "SELLER", "SOLD", "SUPPLIED"],
        )
        sale = next(n for n in compact.nodes if n["kind"] == "event")
        sold = next(e for e in compact.edges if e["predicate"] == "SOLD")
        self.assertEqual(
            sale["scope"],
            {"polarity": "negative", "modality": "prospective", "conditional": True},
        )
        self.assertEqual(sold["scope"], sale["scope"])
        self.assertEqual(sold["source_event"], sale["id"])
        self.assertTrue(all("evidence" not in r for r in compact.nodes + compact.edges))
        self.assertEqual(graph.to_dict(), original)

    def test_labeled_diagram_includes_parallel_edges_and_isolates(self):
        graph = example()
        diagram = present(graph, verbose=False, pretty_print=True)
        self.assertIn("sell (SALE) [negative, prospective, conditional]", diagram)
        self.assertIn("SOLD [negative, prospective, conditional] → 茶 (value)", diagram)
        self.assertIn("SUPPLIED → 茶 (value)", diagram)
        self.assertIn("Ada (entity) [entity:0:3]", diagram)
        self.assertIn("Ada (entity) [entity:30:33]", diagram)
        self.assertNotIn("rains", diagram)
        full = present(graph, verbose=True, pretty_print=True)
        self.assertIn("MENTION_OF → 茶 (value)", full)
        self.assertIn("rains (event) [unresolved]", full)
        self.assertEqual(
            present(DocumentGraph(""), verbose=False, pretty_print=True),
            "No resolved nodes or edges.",
        )

    def test_cli_and_http_deliver_the_selected_representation(self):
        graph = example()
        doc = {"text": "茶"}
        options = [
            {},
            {"verbose": True},
            {"pretty_print": True},
            {"pretty_print": True, "verbose": True},
        ]
        with (
            patch("text_to_graph.server.extract_graph", return_value=graph) as single,
            patch("text_to_graph.server.extract_many", return_value=[graph] * 4),
            patch("text_to_graph.server.backend.devices", return_value={}),
            api() as port,
        ):
            expected = []
            cli = [Path(sys.executable).with_name("text-to-graph"), "--port", str(port)]
            for flags in options:
                with post(port, "graph", doc | flags) as response:
                    if flags.get("pretty_print"):
                        self.assertEqual(
                            response.headers.get_content_type(), "text/plain"
                        )
                        self.assertEqual(
                            response.headers.get_content_charset(), "utf-8"
                        )
                        expected.append(response.read().decode())
                    else:
                        self.assertEqual(
                            response.headers.get_content_type(), "application/json"
                        )
                        expected.append(json.load(response))
                args = [f"--{k.replace('_', '-')}" for k in flags]
                if flags.get("verbose"):
                    args.append("茶")
                result = subprocess.run(
                    [*cli, *args],
                    input="茶",
                    text=True,
                    capture_output=True,
                    check=True,
                )
                single.assert_called_with("茶", language_code=None, word_senses=False)
                if flags.get("pretty_print"):
                    self.assertEqual(result.stdout, expected[-1] + "\n")
                else:
                    self.assertEqual(json.loads(result.stdout), expected[-1])
            self.assertEqual(set(expected[0]), {"nodes", "edges"})
            self.assertEqual(expected[1], graph.to_dict())
            self.assertNotIn("MENTION_OF", expected[2])
            self.assertIn("MENTION_OF", expected[3])
            for flag in ("verbose", "pretty_print"):
                with self.assertRaises(HTTPError) as invalid:
                    post(port, "graph", doc | {flag: "yes"})
                self.assertEqual(invalid.exception.code, 422)
                rejected = subprocess.run(
                    [*cli, "--preload", "en", "--" + flag.replace("_", "-")],
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(rejected.returncode, 2)
            docs = [doc | f for f in options]
            docs.insert(1, doc | {"pretty_print": 1})
            with post(port, "graph/batch", {"documents": docs}) as response:
                rows = json.load(response)["results"]
            self.assertEqual([r["index"] for r in rows], list(range(5)))
            self.assertEqual(rows[1]["error"]["code"], "invalid_document")
            self.assertEqual([r["graph"] for r in rows if "graph" in r], expected)
