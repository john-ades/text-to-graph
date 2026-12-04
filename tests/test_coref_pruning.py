import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace

import torch

from text_to_graph.encoders import Encoders, _keep_short_mentions


class ShortPruningTests(unittest.TestCase):
    def test_token_budget(self):
        for length, non_special, expected in [
            (0, 0, 0),
            (2, 0, 0),
            (3, 1, 1),
            (4, 2, 2),
            (5, 3, 3),
            (6, 4, 4),
            (11, 9, 4),
            (12, 10, 4),
            (15, 13, 4),
            (16, 14, 4),
            (19, 17, 4),
            (20, 18, 5),
            (80, 78, 20),
        ]:
            with self.subTest(length=length):
                word_ids = [None] * (length - non_special) + [0] * non_special
                model = SimpleNamespace(top_lambda=0.25)
                _keep_short_mentions(model, ({"subtoken_map": [word_ids]},))
                # Upstream computes the product in float32 and truncates it.
                self.assertEqual(int(torch.tensor(length) * model.top_lambda), expected)
                if length >= 16:
                    self.assertEqual(model.top_lambda, 0.25)

    def test_one_window_at_a_time_and_restore_after_failure(self):
        short_entered, long_requested, release_short = Event(), Event(), Event()
        observed = []

        class Model(torch.nn.Module):
            top_lambda = 0.25

            def forward(self, batch):
                text = batch["text"]
                observed.append((text, self.top_lambda))
                if text == "short":
                    short_entered.set()
                    if not release_short.wait(5):
                        raise RuntimeError("Short call timed out")
                if text == "failure":
                    raise ValueError("inference failed")

        model = Model()

        def predict(texts):
            (text,) = texts
            size = 20 if text == "long" else 11
            model({"text": text, "subtoken_map": [[None, *range(size - 2), None]]})
            return [SimpleNamespace(get_clusters=lambda as_strings: [])]

        adapter = object.__new__(Encoders)
        adapter.lock = Lock()
        adapter.coref = SimpleNamespace(model=model, predict=predict)

        def long_call():
            long_requested.set()
            return adapter.clusters("long", keep_four=True)

        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(adapter.clusters, "short", keep_four=True)
            self.assertTrue(short_entered.wait(5))
            second = pool.submit(long_call)
            self.assertTrue(long_requested.wait(5))
            release_short.set()
            self.assertEqual(first.result(5), [])
            self.assertEqual(second.result(5), [])
        self.assertEqual(observed[0][0], "short")
        self.assertEqual(int(11 * observed[0][1]), 4)
        self.assertEqual(observed[1], ("long", 0.25))
        with self.assertRaisesRegex(ValueError, "inference failed"):
            adapter.clusters("failure", keep_four=True)
        self.assertEqual(model.top_lambda, 0.25)
        predict(["plain"])  # Bypass the adapter to catch a hook left registered.
        self.assertEqual(observed[-1], ("plain", 0.25))
        adapter.clusters("stock")
        self.assertEqual(observed[-1], ("stock", 0.25))
