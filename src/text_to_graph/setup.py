"""Stage the pinned English checkpoint for offline inference."""

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

from filelock import FileLock

MODEL = "xfbai/AMRBART-large-finetuned-AMR3.0-AMRParsing-v2"
REVISION = "12f7e78e3dfa6f37ddbbf77c4c152b4fc39bc512"
FILES = {
    "config.json": "481e42fbd8790e6f7c60399799e699cdf1cf4f463e4af7182ce74c85862da01b",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "pytorch_model.bin": "febdb7fe8d8295dfbd560e790c741e13ed92f717144dfbf73112f168bc98c3c0",
    "special_tokens_map.json": "8293ae960b0a0852d4d3813118030a1149a3ed9fe37bc2e1e7b3c2e62eb2d4b7",
    "tokenizer_config.json": "0b5a73c71785747fe45fd26f23c1cf624d2012d81ef477cc4412534831fdd415",
    "vocab.json": "a627f69d86941b983bffd05a63aa77ee1ec4fff42c9d74530b91cae81afd0b0c",
}


def model_dir() -> Path:
    if override := os.environ.get("TEXT_TO_GRAPH_MODEL_DIR"):
        root = Path(override).expanduser()
    else:
        src = Path(__file__).resolve().parents[1]
        checkout = src.parent if src.name == "src" else Path.cwd()
        root = checkout / ".cache" / "text-to-graph"
    return root / "amrbart" / REVISION


def verified(path: Path, digest: str) -> bool:
    if not path.is_file():
        return False
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(2**20):
            checksum.update(chunk)
    return checksum.hexdigest() == digest


def _download(name: str, digest: str, cache: Path) -> Path:
    from huggingface_hub import hf_hub_download

    for refresh in (False, True):
        blob = Path(
            hf_hub_download(
                MODEL, name, revision=REVISION, cache_dir=cache, force_download=refresh
            )
        ).resolve()
        if verified(blob, digest):
            return blob
    raise ValueError(f"Checksum mismatch for {name}")


def install(source: Path | None = None) -> Path:
    dest = model_dir()
    dest.mkdir(parents=True, exist_ok=True)
    with (
        FileLock(str(dest / ".setup.lock")),
        tempfile.TemporaryDirectory(dir=dest) as tmp,
    ):
        for name, digest in FILES.items():
            target = dest / name
            if verified(target, digest):
                continue
            staged = Path(tmp) / name
            if source is not None:
                shutil.copyfile(source / name, staged)
                if not verified(staged, digest):
                    raise ValueError(f"Checksum mismatch for {name}")
            else:
                blob = _download(name, digest, dest.parent / "hub")
                try:
                    os.link(blob, staged)
                except OSError:
                    shutil.copyfile(blob, staged)
            staged.replace(target)
    return dest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--from-dir", type=Path, help="install from an existing checkpoint directory"
    )
    cli.add_argument(
        "--identity", action="store_true", help="also install F-Coref and BGE"
    )
    cli.add_argument(
        "--reranker", action="store_true", help="also install the experimental reranker"
    )
    cli.add_argument(
        "--retrieval",
        action="store_true",
        help="also install BGE, ColBERT and the memory search cross-encoder",
    )
    args = cli.parse_args()
    try:
        print(f"Verified English AMRBART in {install(args.from_dir)}")
        if args.identity or args.reranker:
            from .encoders import checkpoint

            for name in (["coref", "bge"] if args.identity else []) + (
                ["reranker"] if args.reranker else []
            ):
                print(f"Installed {name} at {checkpoint(name, install=True)}")
        if args.retrieval:
            from .encoders import checkpoint
            from .retrieval_models import CHECKPOINTS, retrieval_checkpoint

            if not args.identity:
                print(f"Installed bge at {checkpoint('bge', install=True)}")
            for name in CHECKPOINTS:
                print(f"Installed {name} at {retrieval_checkpoint(name, install=True)}")
    except (OSError, ValueError) as exc:
        cli.exit(1, f"Model setup failed: {exc}\n")
