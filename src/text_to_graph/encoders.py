"""Pinned local encoders for persistent identity resolution."""

from functools import lru_cache
from pathlib import Path
from threading import Lock

from huggingface_hub import hf_hub_download, snapshot_download

from .pipeline import ModelUnavailable
from .setup import model_dir, verified

CHECKPOINTS = {
    "coref": (
        "biu-nlp/f-coref",
        "e91dfff12879495d882ba9460d0c5d5dd44ade59",
        "pytorch_model.bin",
    ),
    "bge": (
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "model.safetensors",
    ),
    "reranker": (
        "knowledgator/gliner-linker-rerank-v1.0",
        "a5bc8d797dc4e29f0b531204a1445684525e12ab",
        "pytorch_model.bin",
    ),
}


WEIGHT_DIGESTS = {
    "coref": "30ea6efe2bce49a857fe8aba41dcfe28b4147f77e3dec9f14100950bf4de1aa5",
    "bge": "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
    "reranker": "cd7862a841583d3634a10f9d230cdcc77a351aeb02e68fdda843271b28a0b9d0",
}


def _keep_short_mentions(model, inputs):
    # F-Coref supplies the tokenizer's word mapping for our one context window.
    # None marks an added special token. Count subtokens, as the model does.
    (word_ids,) = inputs[0]["subtoken_map"]
    length = len(word_ids)
    stock_count = int(length * model.top_lambda)
    if stock_count < 4:
        minimum = min(4, sum(word is not None for word in word_ids))
        if minimum > stock_count:
            # The upstream model floors a float32 product. Aim inside the bin.
            model.top_lambda = (minimum + 0.5) / length


def checkpoint(name, *, install=False):
    repo, revision, weights = CHECKPOINTS[name]
    cache = model_dir().parents[1] / "identity"
    try:
        path = snapshot_download(
            repo,
            revision=revision,
            cache_dir=cache,
            allow_patterns=["*.json", "merges.txt", "vocab.txt", weights],
            local_files_only=not install,
        )
        config = "gliner_config.json" if name == "reranker" else "config.json"
        for filename in (weights, config, "tokenizer.json", "tokenizer_config.json"):
            if not (Path(path) / filename).is_file():
                raise FileNotFoundError(filename)
        if install and not verified(Path(path) / weights, WEIGHT_DIGESTS[name]):
            restored = hf_hub_download(
                repo, weights, revision=revision, cache_dir=cache, force_download=True
            )
            if not verified(Path(restored), WEIGHT_DIGESTS[name]):
                raise ValueError(f"Checksum mismatch for {repo} weights")
        return path
    except OSError as exc:
        raise ModelUnavailable(
            f"Install {repo} with text-to-graph-setup --identity or --reranker"
        ) from exc


class Encoders:
    def __init__(self):
        import logging

        import spacy

        # The upstream module calls basicConfig(INFO) at import time.
        previous_level = logging.getLogger().level
        from fastcoref import FCoref

        logging.getLogger().setLevel(previous_level)
        from transformers import AutoModel, AutoTokenizer

        self.coref = FCoref(
            checkpoint("coref"),
            device="cpu",
            nlp=spacy.blank("en"),
            enable_progress_bar=False,
        )
        path = checkpoint("bge")
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.bge = AutoModel.from_pretrained(path).eval()
        self.lock = Lock()

    def prediction(self, text, *, keep_four=False):
        with self.lock:
            if keep_four:
                model = self.coref.model
                original = model.top_lambda
                try:
                    # The hook sees the real tokenization without a second encoding pass.
                    with model.register_forward_pre_hook(_keep_short_mentions):
                        pred = self.coref.predict(texts=[text])[0]
                finally:
                    model.top_lambda = original
            else:
                pred = self.coref.predict(texts=[text])[0]
        return pred

    def clusters(self, text, *, keep_four=False):
        pred = self.prediction(text, keep_four=keep_four)
        return [
            [span for span in cluster if span is not None]
            for cluster in pred.get_clusters(as_strings=False)
        ]

    def short_clusters(self, text):
        return self.clusters(text, keep_four=True)

    def vectors(self, texts):
        import torch

        if not texts:
            return []
        with self.lock, torch.inference_mode():
            tokens = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            vec = self.bge(**tokens).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(vec, dim=1).tolist()


@lru_cache(maxsize=1)
def _load_encoders():
    return Encoders()


_load_lock = Lock()


def encoders():
    with _load_lock:
        return _load_encoders()
