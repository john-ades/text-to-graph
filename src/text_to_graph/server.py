"""Serve the English AMRBART extractor on the loopback interface."""

import argparse
import logging
import os
from contextlib import asynccontextmanager
from threading import Event, Thread
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, SkipValidation, ValidationError

from .graph import DocumentGraph, Segment
from .pipeline import ModelUnavailable, device_name, extract_graph, warmup
from .retrieval import MemoryKind
from .setup import FILES, MODEL, REVISION, model_dir

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    worker = None
    stop = Event()
    if os.environ.get("TTG_INDEXER_ENABLED") == "1":
        from .retrieval_worker import watch

        worker = Thread(
            target=watch, args=(stop,), name="ttg-memory-indexer", daemon=True
        )
        worker.start()
    try:
        yield
    finally:
        stop.set()
        if worker:
            worker.join(timeout=5)


app = FastAPI(title="English text to AMR", version="2", lifespan=lifespan)


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    language: Literal["en"] = "en"
    format: Literal["prose"] = "prose"


class Batch(BaseModel):
    documents: list[SkipValidation[Document]] = Field(min_length=1, max_length=32)


class DocumentError(BaseModel):
    code: Literal["invalid_document", "extraction_failed", "model_unavailable"]
    message: str


class GraphResult(BaseModel):
    index: int
    graph: DocumentGraph


class ErrorResult(BaseModel):
    index: int
    error: DocumentError


@app.get("/health")
def health():
    return {
        "service": "text-to-graph",
        "api_version": 2,
        "language": "en",
        "model": MODEL,
        "model_revision": REVISION,
        "device": device_name(),
        "checkpoint_installed": all((model_dir() / name).is_file() for name in FILES),
    }


@app.post(
    "/v2/graph",
    response_model=DocumentGraph,
    responses={200: {"content": {"text/plain": {"schema": {"type": "string"}}}}},
)
def graph(document: Document, output: Literal["json", "penman"] = "json"):
    try:
        result = extract_graph(document.text, document.language)
    except UnicodeEncodeError as exc:
        raise HTTPException(422, "Document must be valid UTF-8 text") from exc
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return PlainTextResponse(result.to_penman()) if output == "penman" else result


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    source_id: str = Field(min_length=1)
    collection: str = Field(default="default", min_length=1)
    sequence: int = Field(default=0, ge=0)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    collection: str = Field(default="default", min_length=1)
    k: int = Field(default=10, ge=1, le=100, strict=True)
    kinds: list[MemoryKind] | None = Field(default=None, min_length=1)


class SearchResponse(BaseModel):
    collection: str
    indexed_revision: str | None
    query: dict
    results: list[dict]
    diagnostics: dict


def retrieval_request(operation, **parameters):
    from neo4j.exceptions import ServiceUnavailable, SessionExpired
    from qdrant_client.http.exceptions import ApiException

    from .store import StoreUnavailable

    try:
        return operation(**parameters)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (
        ModelUnavailable,
        StoreUnavailable,
        ServiceUnavailable,
        SessionExpired,
        ApiException,
        OSError,
    ) as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/v2/search", response_model=SearchResponse)
def search(request: SearchRequest):
    from .retrieval import search_memory

    return retrieval_request(search_memory, **request.model_dump(exclude_none=True))


@app.get("/v2/index/progress")
def index_progress(collection: str = Query(default="default", min_length=1)):
    from .retrieval import indexing_progress

    return retrieval_request(indexing_progress, collection=collection)


class IngestReceipt(BaseModel):
    collection: str
    source_id: str
    sequence: int
    delta_ids: list[str]


class MentionEvidence(BaseModel):
    id: str
    surface: str
    start: int
    end: int
    source_start: int
    source_end: int
    node: str | None
    alignments: list[dict] | None = None
    proposals: list[str] | None = None
    head: tuple[int, int] | None = None
    primary_id: str | None = None
    quotation: tuple[int, int] | None = None
    nonreferential: bool | None = None
    namespace: str | None = None
    identifier: str | None = None
    decisions: list[dict]
    resolution: dict | None = None


class DeltaResponse(BaseModel):
    delta_id: str
    collection: str
    source_id: str
    sequence: int
    text: str
    model: str
    model_revision: str
    collection_order: int | None
    resolver_policy: str | None = None
    resolver_version: int | None
    coref_revision: str | None
    embedding_revision: str | None
    segment: Segment
    mentions: list[MentionEvidence]
    claims: list[dict] | None = None


@app.post("/v2/ingest", response_model=IngestReceipt)
def ingest_document(request: IngestRequest):
    from neo4j.exceptions import ServiceUnavailable, SessionExpired

    from .ingestion import ingest
    from .store import SequenceConflict, StoreUnavailable

    try:
        return ingest(**request.model_dump())
    except SequenceConflict as exc:
        raise HTTPException(
            409, {"expected_sequence": exc.expected, "message": str(exc)}
        ) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (
        ModelUnavailable,
        StoreUnavailable,
        ServiceUnavailable,
        SessionExpired,
    ) as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/v2/deltas/{delta_id}", response_model=DeltaResponse)
def read_delta(delta_id: str, as_of: Annotated[int | None, Query(ge=0)] = None):
    from neo4j.exceptions import ServiceUnavailable, SessionExpired

    from .ingestion import get_delta
    from .store import StoreUnavailable

    try:
        result = get_delta(delta_id) if as_of is None else get_delta(delta_id, as_of)
    except (StoreUnavailable, ServiceUnavailable, SessionExpired) as exc:
        raise HTTPException(503, str(exc)) from exc
    if result is None:
        raise HTTPException(404, "Unknown delta")
    return result


class BatchResponse(BaseModel):
    results: list[GraphResult | ErrorResult]


@app.post("/v2/graph/batch", response_model=BatchResponse)
def graph_batch(batch: Batch):
    results = []
    for index, item in enumerate(batch.documents):
        try:
            document = Document.model_validate(item)
            result = extract_graph(document.text, document.language)
        except ValidationError as exc:
            error = DocumentError(
                code="invalid_document",
                message=str(exc.errors(include_input=False)[0]["msg"]),
            )
        except UnicodeEncodeError:
            error = DocumentError(
                code="invalid_document", message="Document must be valid UTF-8 text"
            )
        except ModelUnavailable as exc:
            error = DocumentError(code="model_unavailable", message=str(exc))
        except Exception as exc:
            logger.exception("Could not extract document %d", index)
            error = DocumentError(code="extraction_failed", message=str(exc))
        else:
            results.append(GraphResult(index=index, graph=result))
            continue
        results.append(ErrorResult(index=index, error=error))
    return BatchResponse(results=results)


def main():
    import uvicorn

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8000)
    cli.add_argument(
        "--with-indexer",
        action="store_true",
        help="run the memory index worker alongside the API",
    )
    cli.add_argument(
        "--device", choices=("cpu", "mps"), help="override TEXT_TO_GRAPH_DEVICE"
    )
    cli.add_argument(
        "--preload", action="store_true", help="open model weights before serving"
    )
    args = cli.parse_args()
    if args.with_indexer:
        os.environ["TTG_INDEXER_ENABLED"] = "1"
    if args.device:
        os.environ["TEXT_TO_GRAPH_DEVICE"] = args.device
    try:
        device_name()
        if args.preload:
            warmup()
    except ModelUnavailable as exc:
        cli.exit(1, f"{exc}\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1)
