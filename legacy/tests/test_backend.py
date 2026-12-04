import os
import unittest
from unittest.mock import patch

from text_to_graph import backend


class BackendSelection(unittest.TestCase):
    def setUp(self):
        backend.selected.cache_clear()
        self.addCleanup(backend.selected.cache_clear)

    def test_unsupported_choices(self):
        for name in ("cuda", "cpu", "unknown"):
            with (
                patch.dict(os.environ, TEXT_TO_GRAPH_BACKEND=name),
                self.assertRaises(ValueError),
            ):
                backend.selected()

    @patch("platform.machine", return_value="x86_64")
    def test_unsupported_host(self, _machine):
        with self.assertRaisesRegex(RuntimeError, "Apple Silicon"):
            backend.selected()

    def test_metal_placement(self):
        self.assertEqual(
            backend.devices(),
            {
                "backend": "metal",
                "nuextract": "mlx",
                "english_coreference": "mps",
                "parser": "cpu",
            },
        )
