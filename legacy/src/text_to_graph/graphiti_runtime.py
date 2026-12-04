"""Stage the optional embedder and connect to an explicitly configured generator."""

import os
from contextlib import contextmanager

from .catalog import asset_path


def install_assets():
    from huggingface_hub import snapshot_download

    snapshot_download(
        "intfloat/multilingual-e5-small",
        revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        local_dir=asset_path("hf/graphiti-e5"),
        allow_patterns=[
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "sentencepiece.bpe.model",
        ],
    )


@contextmanager
def local_client():
    endpoint = os.getenv("TEXT_TO_GRAPH_GRAPHITI_URL")
    if not endpoint:
        raise RuntimeError(
            "Graphiti requires an explicitly configured loopback generator (TEXT_TO_GRAPH_GRAPHITI_URL)"
        )
    from .graphiti_local import generator

    yield generator(endpoint)
