"""Public entry points for reading the published memory index."""

from collections.abc import Sequence
from functools import lru_cache
from typing import Literal, get_args

from .pipeline import extract_graph
from .store import configured_store

MemoryKind = Literal[
    "concept", "triple", "fact", "path", "episode", "group", "procedure"
]
MEMORY_KINDS = get_args(MemoryKind)


@lru_cache(maxsize=1)
def repository():
    from .retrieval_store import Repository

    return Repository(configured_store())


@lru_cache(maxsize=1)
def search_index():
    from .retrieval_index import SearchIndex

    return SearchIndex()


@lru_cache(maxsize=1)
def retrieval_models():
    from .retrieval_models import RetrievalModels

    return RetrievalModels()


def search_memory(
    text: str,
    collection: str = "default",
    k: int = 10,
    *,
    kinds: Sequence[MemoryKind] | None = None,
) -> dict:
    """Rank graph memories in the latest published revision, optionally by result kind."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Supply non-empty English query text")
    if not isinstance(collection, str) or not collection.strip():
        raise ValueError("Supply a collection name")
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("k must be an integer between 1 and 100")
    if kinds is not None and (
        not isinstance(kinds, Sequence)
        or isinstance(kinds, str)
        or not kinds
        or any(kind not in MEMORY_KINDS for kind in kinds)
    ):
        raise ValueError(
            f"kinds must be a nonempty sequence drawn from {', '.join(MEMORY_KINDS)}"
        )

    from .retrieval_search import search_memory_impl

    return search_memory_impl(
        text,
        collection,
        k,
        repository=repository(),
        index=search_index(),
        models=retrieval_models(),
        parser=extract_graph,
        kinds=kinds,
    )


def indexing_progress(collection: str = "default") -> dict:
    if not isinstance(collection, str) or not collection.strip():
        raise ValueError("Supply a collection name")
    return repository().progress(collection)
