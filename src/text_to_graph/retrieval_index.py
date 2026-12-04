"""Independent sparse, dense, and ColBERT searches over immutable snapshots."""

import hashlib
import json
import math
import os
import re
import struct
from collections import Counter, defaultdict
from itertools import islice
from threading import Lock
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient
from qdrant_client import models as qm
from qdrant_client.http.exceptions import UnexpectedResponse

from .retrieval_models import INDEX_VERSION

_TOKEN = re.compile(r"[^\W_]+(?:[-./:][^\W_]+)*")
_CHANNELS = ("sparse", "dense", "colbert")


def sparse_vector(text):
    """L2-normalized log term frequencies with stable, compound-aware dimensions."""
    counts = Counter()
    for compound in _TOKEN.findall(text.casefold()):
        parts = re.split(r"[-./:]", compound)
        terms = [compound, *parts] if len(parts) > 1 else parts
        for term in terms:
            digest = hashlib.blake2s(term.encode(), digest_size=4).digest()
            counts[int.from_bytes(digest, "big")] += 1
    indices = sorted(counts)
    values = [1 + math.log(counts[i]) for i in indices]
    norm = math.sqrt(sum(v * v for v in values))
    return qm.SparseVector(indices=indices, values=[v / norm for v in values])


def _point_id(collection, generation, record_id):
    raw = json.dumps([collection, str(generation), record_id], separators=(",", ":"))
    return str(uuid5(NAMESPACE_URL, raw))


def _encoding_hash(record):
    digest = hashlib.sha256(record["text"].encode())
    centroid = record.get("dense_vector")
    if centroid is not None:
        if len(centroid) != 384 or not all(math.isfinite(v) for v in centroid):
            raise ValueError("dense_vector requires 384 finite coordinates")
        digest.update(b"\x00dense-vector\x00")
        digest.update(struct.pack("<384f", *centroid))
    return digest.hexdigest()


def _scope(collection, generation, kinds=None):
    conditions = [
        qm.FieldCondition(key="collection", match=qm.MatchValue(value=collection)),
        qm.FieldCondition(key="generation", match=qm.MatchValue(value=str(generation))),
    ]
    if kinds:
        conditions.append(
            qm.FieldCondition(key="kind", match=qm.MatchAny(any=list(kinds)))
        )
    return qm.Filter(must=conditions)


class SearchIndex:
    def __init__(self, url=None, *, client=None, collection_name=None):
        self.client = (
            client
            if client is not None
            else QdrantClient(
                url=url or os.getenv("TTG_QDRANT_URL", "http://127.0.0.1:6333"),
                timeout=60,
            )
        )
        self.name = collection_name or os.getenv(
            "TTG_QDRANT_COLLECTION", "ttg_memory_v1"
        )
        self._ready = False
        self._lock = Lock()

    def _ensure(self):
        with self._lock:
            if self._ready:
                return
            if not self.client.collection_exists(self.name):
                try:
                    self.client.create_collection(
                        self.name,
                        vectors_config={
                            "dense": qm.VectorParams(
                                size=384, distance=qm.Distance.COSINE
                            ),
                            "colbert": qm.VectorParams(
                                size=96,
                                distance=qm.Distance.COSINE,
                                multivector_config=qm.MultiVectorConfig(
                                    comparator=qm.MultiVectorComparator.MAX_SIM
                                ),
                                hnsw_config=qm.HnswConfigDiff(m=0),
                            ),
                        },
                        sparse_vectors_config={"sparse": qm.SparseVectorParams()},
                    )
                except UnexpectedResponse as exc:
                    # Another worker may have created the collection after our check.
                    if exc.status_code not in (
                        400,
                        409,
                    ) or not self.client.collection_exists(self.name):
                        raise
            for field in ("collection", "generation", "kind"):
                self.client.create_payload_index(
                    self.name,
                    field_name=field,
                    field_schema=qm.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            self._ready = True

    def stage(
        self, collection, generation, records, models, *, previous_generation=None
    ):
        """Stage one generation in bounded batches. The coordinator publishes after success."""
        self._ensure()
        version = getattr(models, "index_version", INDEX_VERSION)
        records = iter(records)
        count = 0
        while batch := list(islice(records, 16)):
            hashes = [_encoding_hash(r) for r in batch]
            previous = {}
            if previous_generation is not None:
                ids = [
                    _point_id(collection, previous_generation, r["id"]) for r in batch
                ]
                for hit in self.client.retrieve(
                    self.name, ids, with_payload=True, with_vectors=True
                ):
                    previous[hit.payload["record_id"]] = hit
            vectors = []
            changed = []
            for i, record in enumerate(batch):
                old = previous.get(record["id"])
                if (
                    old
                    and old.payload["encoding"] == version
                    and old.payload["text_hash"] == hashes[i]
                ):
                    vectors.append(old.vector)
                else:
                    vectors.append(None)
                    changed.append(i)
            if changed:
                texts = [batch[i]["text"] for i in changed]
                # Hierarchy nodes supply their ABIT centroid. Other documents
                # use the BGE representation of their own searchable text.
                need_dense = [
                    i for i in changed if batch[i].get("dense_vector") is None
                ]
                dense = dict(
                    zip(
                        need_dense,
                        models.dense([batch[i]["text"] for i in need_dense]),
                        strict=True,
                    )
                )
                matrices = models.colbert(texts)
                for i, matrix in zip(changed, matrices, strict=True):
                    vec = dense[i] if i in dense else batch[i]["dense_vector"]
                    values = {"dense": vec, "colbert": matrix}
                    sparse = sparse_vector(batch[i]["text"])
                    if sparse.indices:
                        values["sparse"] = sparse
                    vectors[i] = values
            points = [
                qm.PointStruct(
                    id=_point_id(collection, generation, record["id"]),
                    vector=vec,
                    payload={
                        "collection": collection,
                        "generation": str(generation),
                        "kind": record["kind"],
                        "record_id": record["id"],
                        "text_hash": digest,
                        "encoding": version,
                    },
                )
                for record, vec, digest in zip(batch, vectors, hashes, strict=True)
            ]
            self.client.upsert(self.name, points=points, wait=True)
            count += len(batch)
        return count

    def search(self, collection, generation, query, models, *, limit=30, kinds=None):
        """Search each index over all eligible points, including an exact token MaxSim scan."""
        return self.search_many(
            collection, generation, [query], models, limit=limit, kinds=kinds
        )[0]

    def search_many(
        self, collection, generation, queries, models, *, limit=30, kinds=None
    ):
        """Encode distinct query texts together and preserve each input's independent lane rankings."""
        queries = list(queries)
        out = [{name: [] for name in _CHANNELS} for _ in queries]
        if limit <= 0 or (kinds is not None and not kinds):
            return out
        positions = defaultdict(list)
        for i, query in enumerate(queries):
            if query.strip():
                positions[query].append(i)
        scope = _scope(collection, generation, kinds)
        distinct = iter(positions)
        # Bound each network request to at most 24 lane searches and eight token matrices.
        while batch := list(islice(distinct, 8)):
            lanes = []
            requests = []
            encoded = zip(
                batch,
                models.dense(batch),
                models.colbert(batch, query=True),
                strict=True,
            )
            for query, dense, colbert in encoded:
                sparse = sparse_vector(query)
                vectors = {"dense": dense, "colbert": colbert}
                if sparse.indices:
                    vectors["sparse"] = sparse
                for lane, vector in vectors.items():
                    lanes.append((query, lane))
                    requests.append(
                        qm.QueryRequest(
                            query=vector,
                            using=lane,
                            filter=scope,
                            limit=limit,
                            params=qm.SearchParams(exact=True)
                            if lane == "colbert"
                            else None,
                            with_payload=["record_id"],
                            with_vector=False,
                        )
                    )
            responses = self.client.query_batch_points(self.name, requests=requests)
            for (query, lane), response in zip(lanes, responses, strict=True):
                hits = [(p.payload["record_id"], p.score) for p in response.points]
                hits.sort(key=lambda x: (-x[1], x[0]))
                for i in positions[query]:
                    out[i][lane] = hits.copy()
        return out

    def discard(self, collection, generation):
        """Remove a staging generation after its coordinator confirms it was never published."""
        if self.client.collection_exists(self.name):
            self.client.delete(
                self.name,
                points_selector=qm.FilterSelector(
                    filter=_scope(collection, generation)
                ),
                wait=True,
            )
