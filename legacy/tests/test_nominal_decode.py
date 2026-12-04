from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import mlx.core as mx

from text_to_graph import models
from text_to_graph.nominal_decode import NominalDecoder


class VerifiedNouns(TestCase):
    def test_only_verified_syntax_label_and_stop_complete_the_record(self):
        for steps, label, expected in (
            ([[1, 0], [2], [3, 4]], "E", {"n0": "E"}),
            ([[0, 0]], "E", None),
            ([[1, 0], [2]], "X", None),
            ([[1, 0], [2], [3, 0]], "E", None),
        ):
            with self.subTest(steps=steps, label=label):
                decoder = NominalDecoder(Mock(), Mock())
                decoder.tokenizer.encode.side_effect = [[1, 0], [3]]
                decoder.tokenizer.decode.return_value = label
                decoder.tokenizer.eos_token_id = 4
                decoder.lm.side_effect = [
                    SimpleNamespace(logits=mx.eye(5)[mx.array(ids)][None])
                    for ids in steps
                ]
                self.assertEqual(decoder._read([], [0], 10, ["n0"]), expected)
                if expected:
                    calls = decoder.lm.call_args_list
                    self.assertEqual(calls[1].args[0].tolist(), [[0]])
                    self.assertEqual(
                        calls[2].kwargs["position_ids"].tolist(), [[13, 14]]
                    )

    def test_discarded_attempt_uses_original_prompt_and_all_keys(self):
        decoder, generate = Mock(), Mock()
        decoder.classify.return_value = None
        generate.return_value.text = '{"n0": "N", "n1": "E"}'
        processor = Mock()
        processor.apply_chat_template.return_value = "rendered prompt"
        with (
            patch.object(models, "extractor", return_value=(Mock(), processor)),
            patch.object(models, "_nominal_decoder", return_value=decoder),
            patch("mlx_vlm.generate", generate),
        ):
            result = models.classify_occurrences(
                "A printed report mentioned the inspection.",
                {"n0": (10, 16), "n1": (31, 41)},
                ("event", "non_event", "unclear"),
                "Classify both nouns.",
            )
        self.assertEqual(result, {"n0": "non_event", "n1": "event"})
        self.assertEqual(
            generate.call_args.kwargs["prompt"], decoder.classify.call_args.args[0]
        )
