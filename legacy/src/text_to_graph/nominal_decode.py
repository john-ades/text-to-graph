"""Verify the fixed JSON around NuExtract's single-token noun labels on Metal."""

import json
from functools import lru_cache

import mlx.core as mx
from mlx_vlm.apc import snapshot_prompt_cache_row
from mlx_vlm.generate.common import DEFAULT_PREFILL_STEP_SIZE, wired_limit

from .mentions import NOUN_PROMPT


class NominalDecoder:
    def __init__(self, model, processor):
        self.lm = model.language_model
        self.tokenizer = processor.tokenizer
        self._instructions = lru_cache(maxsize=3)(self._prefill)

    def _prefill(self, tokens):
        # Cache only the schema and fixed instructions. The recurrent layers
        # and attention layers both need a private copy for each document.
        cache = self.lm.make_cache()
        self.lm(
            mx.array([tokens]),
            cache=cache,
            position_ids=mx.arange(len(tokens))[None],
            logits_to_keep=1,
        )
        mx.eval([layer.state for layer in cache])
        return cache

    def classify(self, prompt, keys):
        if not 1 <= len(keys) <= 8 or tuple(keys) != tuple(
            f"n{i}" for i in range(len(keys))
        ):
            return None
        header, marker, instructions = prompt.partition("【instructions_start】")
        if not marker or not instructions.startswith(NOUN_PROMPT + " Parsed context: "):
            return None
        ids = self.tokenizer.encode(prompt)
        prefix = tuple(self.tokenizer.encode(header + marker + NOUN_PROMPT))
        if len(ids) > DEFAULT_PREFILL_STEP_SIZE or tuple(ids[: len(prefix)]) != prefix:
            return None

        with wired_limit(self.lm):
            try:
                return self._read(
                    self._instructions(prefix), ids[len(prefix) :], len(prefix), keys
                )
            finally:
                mx.clear_cache()

    def _read(self, instructions, pending, offset, keys):
        cache = snapshot_prompt_cache_row(instructions)
        if cache is None:
            return None

        def predict(tokens, count):
            nonlocal offset
            logits = self.lm(
                mx.array([tokens]),
                cache=cache,
                position_ids=mx.arange(offset, offset + len(tokens))[None],
                logits_to_keep=count,
            ).logits[0]
            offset += len(tokens)
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            return mx.argmax(logprobs, axis=-1).tolist()

        answers = {}
        for key in keys:
            syntax = ('", ' if answers else "{") + json.dumps(key) + ': "'
            header = self.tokenizer.encode(syntax, add_special_tokens=False)
            # Each proposed syntax token must be the greedy continuation of
            # its own prefix. Choose the actual label with a single-token
            # forward pass, as in the ordinary decoder.
            if predict(pending + header[:-1], len(header)) != header:
                return None
            (token,) = predict(header[-1:], 1)
            label = self.tokenizer.decode([token])
            if label not in ("E", "N", "U"):
                return None
            answers[key] = label
            pending = [token]
        closing = self.tokenizer.encode('"}', add_special_tokens=False)
        if predict(pending + closing, len(closing) + 1) == [
            *closing,
            self.tokenizer.eos_token_id,
        ]:
            return answers
        return None
