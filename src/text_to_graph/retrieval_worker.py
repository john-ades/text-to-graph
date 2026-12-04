"""Project changed source partitions and publish one searchable collection generation."""

import argparse
import logging
from threading import Event, Thread

import numpy as np
from abit_clustering import ABITClustering

from .retrieval_store import FORMAT, LEASE_SECONDS
from .store import key

log = logging.getLogger(__name__)


def episode_groups(collection, source, episodes, vectors):
    """Map ABIT's positional leaves back onto ordered native sentence IDs."""
    if len(episodes) < 2:
        return []
    embeddings = np.asarray(vectors, dtype=np.float32)
    if (
        embeddings.ndim != 2
        or len(embeddings) != len(episodes)
        or not np.isfinite(embeddings).all()
    ):
        raise ValueError("Invalid sentence vectors for episode hierarchy")
    tree = ABITClustering(max_tokens=None, rebuild_frequency=1)
    tree.fit(embeddings, np.ones(len(episodes), dtype=int))
    out = []
    # Iterative postorder also handles very deep skewed source hierarchies.
    stack = [(tree.tree_, False)]
    by_node = {}
    while stack:
        node, visited = stack.pop()
        if not node.children:
            i = int(node.label)
            by_node[id(node)] = (episodes[i]["id"], i, i)
        elif not visited:
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(node.children))
        else:
            children = [by_node[id(child)] for child in node.children]
            ids = [v[0] for v in children]
            first, last = children[0][1], children[-1][2]
            center = np.asarray(node.mean_encoding)
            # BGE outputs unit vectors, so this ranks by cosine with the mean.
            representative = first + int(
                np.argmax(embeddings[first : last + 1] @ center)
            )
            sample = episodes[representative]
            group_id = key("abit-group", FORMAT, collection, source, ids)
            out.append(
                {
                    "kind": "group",
                    "id": group_id,
                    "collection": collection,
                    "source_id": source,
                    "children": ids,
                    "start": episodes[first]["start"],
                    "end": episodes[last]["end"],
                    "leaf_count": node.total_samples,
                    "representative_id": sample["id"],
                    "dense_vector": center.tolist(),
                    "text": sample["text"],
                    "evidence": sample["evidence"],
                }
            )
            by_node[id(node)] = (group_id, first, last)
    return out


def procedure_records(collection, procedures):
    out = []
    for proc in procedures:
        text = "\n".join(
            [
                proc["name"],
                proc["text"],
                *proc["preconditions"],
                *(f"{i}. {step}" for i, step in enumerate(proc["steps"], 1)),
            ]
        )
        out.append(
            {
                "id": key("procedure", collection, proc["id"]),
                "kind": "procedure",
                "collection": collection,
                "procedure_id": proc["id"],
                "name": proc["name"],
                "body": proc["text"],
                "text": text,
                "steps": proc["steps"],
                "preconditions": proc["preconditions"],
                "evidence": [],
            }
        )
    return out


class Worker:
    def __init__(self, repository, index, models):
        self.repository, self.index, self.models = repository, index, models

    def _source(self, data, source, head):
        from .retrieval_graph import project_delta

        col = data["collection"]
        records, episodes = [], []
        for delta in self.repository.deltas(col, source, head, data["order"]):
            projected = project_delta(delta)
            records.extend(projected)
            episodes.extend(r for r in projected if r["kind"] == "episode")
        vectors = self.repository.vectors([r["text"] for r in episodes], self.models)
        records.extend(episode_groups(col, source, episodes, vectors))
        return records

    def _collection(self, collection):
        repo = self.repository
        data = repo.inputs(collection)
        changed = repo.changed(data)
        if not changed:
            return False
        token, abandoned = repo.claim(collection, data["revision"])
        if not token:
            return False
        stop, lease_lost = Event(), Event()

        def heartbeat():
            while not stop.wait(LEASE_SECONDS / 3):
                try:
                    if not repo.renew(collection, token):
                        lease_lost.set()
                        return
                except Exception:
                    log.exception("Retrieval lease renewal failed for %s", collection)

        thread = Thread(target=heartbeat, name="retrieval-lease", daemon=True)
        thread.start()
        try:
            if abandoned and not repo.published(collection, abandoned):
                self.index.discard(collection, abandoned)
            manifest = data["previous"].copy()
            for part in changed:
                if lease_lost.is_set():
                    raise RuntimeError("Retrieval worker lost its publication lease")
                if part not in data["target"]:
                    manifest.pop(part, None)
                    continue
                version = data["target"][part]
                if part == "p":
                    records = procedure_records(collection, data["procedures"])
                else:
                    records = self._source(data, part[2:], int(version))
                block = repo.save_block(collection, part, version, records)
                manifest[part] = {"version": [FORMAT, version], "block": block}
            records = repo.records([p["block"] for p in manifest.values()])
            self.index.stage(
                collection,
                token,
                records,
                self.models,
                previous_generation=data["revision"],
            )
            if repo.publish(data, token, manifest) or repo.published(collection, token):
                return True
            self.index.discard(collection, token)
            return False
        except Exception as exc:
            # A response lost after commit can leave a perfectly good generation. Never delete it.
            if repo.published(collection, token):
                return True
            try:
                self.index.discard(collection, token)
            except Exception:
                log.exception(
                    "Could not clean abandoned retrieval generation %s", token
                )
            repo.release(collection, token, str(exc)[:500])
            raise
        finally:
            stop.set()
            thread.join()

    def run_once(self, collection=None):
        self.repository.setup()
        collections = (
            [collection] if collection is not None else self.repository.collections()
        )
        completed = 0
        first_error = None
        for name in collections:
            try:
                completed += int(self._collection(name))
            except Exception as exc:
                log.exception("Could not publish retrieval collection %s", name)
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
        return completed


def configured_worker():
    from .retrieval import repository, retrieval_models, search_index

    return Worker(repository(), search_index(), retrieval_models())


def watch(stop_event, collection=None, interval=5):
    if interval <= 0:
        raise ValueError("Polling interval must be positive")
    worker = None
    while not stop_event.is_set():
        try:
            if worker is None:
                worker = configured_worker()
            worker.run_once(collection)
        except Exception:
            log.exception("Retrieval worker will retry after %.1f seconds", interval)
        stop_event.wait(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="reconcile once, then exit")
    parser.add_argument("--collection", help="limit indexing to one collection")
    parser.add_argument(
        "--interval", type=float, default=5, help="poll interval in seconds"
    )
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if args.once:
        print(configured_worker().run_once(args.collection))
    else:
        try:
            watch(Event(), args.collection, args.interval)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
