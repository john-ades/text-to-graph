import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from fastapi.testclient import TestClient

from text_to_graph import search_memory
from text_to_graph.cli import main
from text_to_graph.server import app


class SearchInterfaces(unittest.TestCase):
    def test_http_and_cli_forward_the_same_search_parameters(self):
        reply = {
            "collection": "archive",
            "indexed_revision": "abc",
            "query": {},
            "results": [],
            "diagnostics": {},
        }
        with patch(
            "text_to_graph.retrieval.search_memory", return_value=reply
        ) as search:
            response = TestClient(app).post(
                "/v2/search",
                json={
                    "text": "Mira thanked Jo.",
                    "collection": "archive",
                    "k": 4,
                    "kinds": ["fact", "path"],
                },
            )
            self.assertEqual(response.json(), reply)
            search.assert_called_once_with(
                text="Mira thanked Jo.",
                collection="archive",
                k=4,
                kinds=["fact", "path"],
            )
            search.reset_mock()
            with patch(
                "sys.argv",
                [
                    "text-to-graph",
                    "--search",
                    "--collection",
                    "archive",
                    "--k",
                    "4",
                    "--kind",
                    "fact",
                    "--kind",
                    "path",
                    "Mira thanked Jo.",
                ],
            ):
                output = io.StringIO()
                with redirect_stdout(output):
                    main()
            self.assertEqual(json.loads(output.getvalue()), reply)
            search.assert_called_once_with(
                text="Mira thanked Jo.",
                collection="archive",
                k=4,
                kinds=["fact", "path"],
            )

    def test_reject_invalid_public_arguments_before_opening_services(self):
        client = TestClient(app)
        for payload in (
            {"text": " "},
            {"text": "x", "k": 0},
            {"text": "x", "k": True},
            {"text": "x", "collection": " "},
            {"text": "x", "kinds": ["made-up"]},
            {"text": "x", "kinds": []},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(
                    client.post("/v2/search", json=payload).status_code, 422
                )
                with self.assertRaises(ValueError):
                    search_memory(**payload)

    def test_progress_endpoint(self):
        with patch(
            "text_to_graph.retrieval.indexing_progress", return_value={"pending": True}
        ) as progress:
            response = TestClient(app).get(
                "/v2/index/progress", params={"collection": "notes"}
            )
        progress.assert_called_once_with(collection="notes")
        self.assertEqual(response.json(), {"pending": True})
