"""Local retrieval encoders. Network access is confined to explicit model setup."""

import string
from functools import cached_property
from pathlib import Path
from threading import Lock

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertConfig,
    BertModel,
)

from .encoders import CHECKPOINTS as IDENTITY_CHECKPOINTS
from .encoders import checkpoint
from .pipeline import ModelUnavailable
from .setup import model_dir, verified

_COMMON_FILES = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
CHECKPOINTS = {
    "colbert": (
        "answerdotai/answerai-colbert-small-v1",
        "934fa8bb4ce2284f4c2baa232d81aca4d076fa5e",
        {
            **_COMMON_FILES,
            "config.json": "8a7ef3067ec44d7909d28daaf0cd52a6739a25e689252789b0927c593e17b121",
            "tokenizer_config.json": "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53",
            "special_tokens_map.json": "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
            "model.safetensors": "35bb6ef696cc88b3d18b7520273dfd25315f6c47d265142ba13bba38678c92b6",
        },
    ),
    "cross_encoder": (
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        {
            **_COMMON_FILES,
            "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
            "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
            "special_tokens_map.json": "3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6",
            "model.safetensors": "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
        },
    ),
}
# Bump if tokenization, lexical weighting or document encoding changes.
INDEX_VERSION = f"v1/{IDENTITY_CHECKPOINTS['bge'][1]}/{CHECKPOINTS['colbert'][1]}"


def retrieval_checkpoint(name, *, install=False):
    repo, revision, files = CHECKPOINTS[name]
    cache = model_dir().parents[1] / "retrieval"
    for filename, digest in files.items():
        args = {
            "repo_id": repo,
            "filename": filename,
            "revision": revision,
            "cache_dir": cache,
        }
        try:
            path = Path(hf_hub_download(**args, local_files_only=not install))
            if install and not verified(path, digest):
                path = Path(hf_hub_download(**args, force_download=True))
                if not verified(path, digest):
                    raise ValueError(f"Checksum mismatch for {repo}/{filename}")
        except OSError as exc:
            raise ModelUnavailable(
                f"Missing {repo}/{filename}. Run text-to-graph-setup --retrieval."
            ) from exc
    return path.parent


def _batches(texts, size=16):
    for start in range(0, len(texts), size):
        yield texts[start : start + size]


class RetrievalModels:
    """Lazily load frozen encoders on CPU without initializing the coreference model."""

    index_version = INDEX_VERSION

    def __init__(self):
        self._tokenizer_lock = Lock()

    def _tokenize(self, tokenizer, *args, **kwargs):
        # Fast tokenizers change backend padding and truncation settings per call.
        with self._tokenizer_lock:
            return tokenizer(*args, **kwargs)

    @cached_property
    def _dense_model(self):
        try:
            path = checkpoint("bge")
        except ModelUnavailable as exc:
            raise ModelUnavailable(
                "Install BGE with text-to-graph-setup --retrieval"
            ) from exc
        return (
            AutoTokenizer.from_pretrained(path, local_files_only=True),
            AutoModel.from_pretrained(path, local_files_only=True).eval(),
        )

    @cached_property
    def _colbert_model(self):
        path = retrieval_checkpoint("colbert")
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        config = BertConfig.from_pretrained(path, local_files_only=True)
        weights = load_file(path / "model.safetensors")
        encoder = BertModel(config, add_pooling_layer=False).eval()
        bert_weights = {k[5:]: v for k, v in weights.items() if k.startswith("bert.")}
        missing, _ = encoder.load_state_dict(bert_weights, strict=False)
        if set(missing).intersection(dict(encoder.named_parameters())):
            raise ModelUnavailable(f"Incomplete ColBERT backbone: {missing}")
        punctuation = torch.tensor(
            [tok.encode(ch, add_special_tokens=False)[0] for ch in string.punctuation]
        )
        return tok, encoder, weights["linear.weight"], punctuation

    @cached_property
    def _cross_model(self):
        path = retrieval_checkpoint("cross_encoder")
        return (
            AutoTokenizer.from_pretrained(path, local_files_only=True),
            AutoModelForSequenceClassification.from_pretrained(
                path, local_files_only=True
            ).eval(),
        )

    @torch.inference_mode()
    def dense(self, texts):
        vectors = []
        for batch in _batches(texts):
            tok, model = self._dense_model
            inputs = self._tokenize(
                tok,
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            hidden = model(**inputs).last_hidden_state[:, 0]
            vectors.extend(torch.nn.functional.normalize(hidden, dim=-1).tolist())
        return vectors

    @torch.inference_mode()
    def colbert(self, texts, *, query=False):
        vectors = []
        for batch in _batches(texts):
            tok, model, projection, punctuation = self._colbert_model
            tokenized = self._tokenize(
                tok,
                batch,
                padding="max_length" if query else True,
                truncation=True,
                max_length=(32 if query else 300) - 1,
                return_tensors="pt",
            )
            ids = tokenized.input_ids
            mask = tokenized.attention_mask
            marker = tok.convert_tokens_to_ids("[unused0]" if query else "[unused1]")
            ids = torch.cat(
                (ids[:, :1], torch.full_like(ids[:, :1], marker), ids[:, 1:]), 1
            )
            mask = torch.cat(
                (mask[:, :1], torch.ones_like(mask[:, :1]), mask[:, 1:]), 1
            )
            if query:
                # ColBERT augments short queries with masked positions. The mask-token
                # outputs contribute to MaxSim, while their attention mask stays zero.
                ids = ids.masked_fill(mask == 0, tok.mask_token_id)
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
            rows = torch.nn.functional.normalize(
                torch.nn.functional.linear(hidden, projection), dim=-1
            )
            if query:
                vectors.extend(rows.tolist())
            else:
                keep = mask.bool() & ~torch.isin(ids, punctuation)
                vectors.extend(row[valid].tolist() for row, valid in zip(rows, keep))
        return vectors

    @torch.inference_mode()
    def rerank(self, query, texts):
        """Return one MS MARCO relevance logit for each (query, candidate) pair."""
        scores = []
        for batch in _batches(texts):
            tok, model = self._cross_model
            inputs = self._tokenize(
                tok,
                [query] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            scores.extend(model(**inputs).logits[:, 0].tolist())
        return scores
