"""Ordered, resumable ingestion. Each committed sentence is independently readable."""

from copy import copy

from .encoders import encoders
from .identity import prepare
from .pipeline import parse_sentence, sentence_spans
from .store import configured_store, key


def ingest(
    text: str, source_id: str, sequence: int = 0, collection: str = "default"
) -> dict:
    """Append a complete English passage and return its durable segment IDs."""
    return ingest_passage(configured_store(), text, source_id, sequence, collection)


def ingest_passage(
    store,
    text,
    source_id,
    sequence=0,
    collection="default",
    *,
    parser=parse_sentence,
    models=None,
    coref=True,
    dense=True,
    rerank=None,
    spans=None,
):
    if (
        not isinstance(text, str)
        or not isinstance(source_id, str)
        or not source_id.strip()
        or not isinstance(collection, str)
        or not collection.strip()
        or type(sequence) is not int
        or sequence < 0
    ):
        raise ValueError(
            "Supply English text, a source ID, a collection, and a nonnegative sequence"
        )
    store.setup()
    with store.session() as session:
        pid, sid, base, written, complete, version, policy = session.execute_write(
            store.begin, collection, source_id, sequence, text, with_policy=True
        )
        if not complete and (store.resolver_version, store.v5_policy) != (
            version,
            policy,
        ):
            store = copy(store)
            store.resolver_version, store.v5_policy = version, policy
            store.ready = False
            store.setup()
        count = written
        if not complete:
            for i, (start, end) in enumerate(
                spans if spans is not None else sentence_spans(text)
            ):
                count = i + 1
                if i < written:
                    continue
                raw = text[start:end]
                seg = parser(raw, f"s{i + 1}", base + start, base + end)
                history = (
                    session.execute_read(store.history, sid, sequence, i)
                    if (seg.graph or store.resolver_version in {4, 5}) and coref
                    else []
                )
                if (
                    (seg.graph or store.resolver_version in {4, 5})
                    and models is None
                    and (coref or dense)
                ):
                    models = encoders()
                mentions = prepare(
                    seg,
                    raw,
                    history,
                    models,
                    coref=coref,
                    dense=dense,
                    revisable=store.resolver_version in {3, 4, 5},
                    verify=store.verify_links,
                    select_phrase=store.select_phrase,
                    alternatives=store.use_readings,
                    span_grounded=store.resolver_version in {4, 5},
                )
                session.execute_write(
                    store.append,
                    collection,
                    sid,
                    pid,
                    sequence,
                    i,
                    seg,
                    mentions,
                    rerank,
                    coref,
                    dense,
                    raw,
                )
            session.execute_write(store.finish, collection, sid, pid, sequence, count)
        return dict(
            collection=collection,
            source_id=source_id,
            sequence=sequence,
            delta_ids=[key(pid, i) for i in range(count)],
        )


def get_delta(delta_id: str, as_of: int | None = None) -> dict | None:
    """Read native AMR and the evidence for each identity decision."""
    store = configured_store()
    store.setup()
    with store.session() as session:
        return session.execute_read(store.read, delta_id, as_of)
