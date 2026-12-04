"""Resolve the process-wide inference configuration without loading checkpoints."""

import os
from functools import lru_cache

BACKENDS = ("auto", "metal")


@lru_cache(maxsize=1)
def selected():
    choice = os.environ.get("TEXT_TO_GRAPH_BACKEND", "auto")
    if choice not in BACKENDS:
        raise ValueError(f"Unknown inference backend {choice!r}")
    import platform

    if platform.system() == "Darwin" and platform.machine() == "arm64":
        import mlx.core as mx
        import torch

        if mx.metal.is_available() and torch.backends.mps.is_available():
            return "metal"
    raise RuntimeError(
        "NuExtract requires Apple Silicon with MLX Metal and PyTorch MPS"
    )


def devices():
    backend = selected()
    return {
        "backend": backend,
        "nuextract": "mlx",
        "english_coreference": "mps",
        "parser": "cpu",
    }
