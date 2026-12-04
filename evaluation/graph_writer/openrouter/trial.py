"""Prepare the frozen trial, call only the requested hosted writer, or run local controls."""

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from dotenv import dotenv_values

from evaluation.graph_writer.read import PRESENT
from evaluation.graph_writer.run import SCHEMA, SYSTEM, offsets

HERE = Path(__file__).resolve().parent
OUT = Path("build/bonsai27-xhigh")
MODEL = "prism-ml/ternary-bonsai-2-27b"


def load(path):
    return (
        [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    )


def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare():
    docs = json.loads((HERE / "results.json").read_text())["documents"]
    records = [
        {
            "id": d["id"],
            "text": d["text"],
            "hints": d["syntax_rows_id_word_pos_head_dependency"],
        }
        for d in docs
    ]
    (OUT / "inputs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    )


def write_graphs(docs, *, retry_errors_only=False):
    key = dotenv_values(".env", interpolate=False)["OPENROUTER_KEY"]
    path = OUT / "writes.jsonl"
    old = {r["digest"]: r for r in load(path)}
    prior_inputs = {(r["id"], r["arm"]): r["digest"] for r in old.values()}
    jobs = []
    for d in docs:
        for arm in ("source", "hinted"):
            content = (
                d["text"]
                if arm == "source"
                else json.dumps(
                    {
                        "passage": d["text"],
                        "syntax_rows_id_word_pos_head_dependency": d["hints"],
                    },
                    ensure_ascii=False,
                )
            )
            req = {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": content},
                ],
                "temperature": 0,
                "seed": 42,
                "max_tokens": 24576,
                "reasoning": {"effort": "xhigh", "exclude": True},
                "provider": {"require_parameters": True},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "graph", "strict": True, "schema": SCHEMA},
                },
            }
            digest = hashlib.sha256(
                json.dumps([d["id"], arm, req], sort_keys=True).encode()
            ).hexdigest()
            if prior_inputs.get((d["id"], arm), digest) != digest:
                raise ValueError(
                    f"Checkpoint input or protocol changed for {d['id']} / {arm}"
                )
            if retry_errors_only and digest not in old:
                continue
            if digest not in old or "error" in old[digest]:
                jobs.append((d, arm, req, digest))
    random.Random(637).shuffle(jobs)

    def call(job):
        d, arm, req, digest = job
        row = {"id": d["id"], "arm": arm, "digest": digest}
        start = time.monotonic()
        for attempt in range(3):
            try:
                pieces = []
                with httpx.stream(
                    "POST",
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={"Authorization": "Bearer " + key},
                    json={
                        **req,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                    timeout=httpx.Timeout(2400, connect=20),
                ) as res:
                    if res.status_code in (429, 502, 503, 504) and attempt < 2:
                        time.sleep(3 * (attempt + 1))
                        continue
                    if res.status_code != 200:
                        return {**row, "error": f"HTTP {res.status_code}"}
                    for line in res.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        if line[6:] == "[DONE]":
                            break
                        body = json.loads(line[6:])
                        if body.get("error"):
                            return {
                                **row,
                                "error": str(
                                    body["error"].get("code", "provider error")
                                ),
                            }
                        if body.get("id") and not row.get("request_id"):
                            row.update(
                                request_id=body["id"],
                                provider=body.get("provider"),
                                model=body.get("model"),
                            )
                            append(
                                OUT / "started.jsonl", {**row, "attempt": attempt + 1}
                            )
                        if body.get("usage"):
                            row["usage"] = body["usage"]
                        for choice in body.get("choices", []):
                            pieces.append(choice.get("delta", {}).get("content") or "")
                            if choice.get("finish_reason"):
                                row["finish"] = choice["finish_reason"]
                row["seconds"] = round(time.monotonic() - start, 3)
                if not row.get("finish") or not row.get("usage"):
                    return {**row, "error": "incomplete transport"}
                raw = "".join(pieces)
                try:
                    links = json.loads(raw)["links"]
                    if (
                        row["finish"] != "stop"
                        or not isinstance(links, list)
                        or any(
                            not isinstance(e, list)
                            or len(e) != 4
                            or not all(isinstance(s, str) and s.strip() for s in e)
                            for e in links
                        )
                    ):
                        raise ValueError
                except (TypeError, KeyError, ValueError):
                    return {**row, "links": [], "invalid": raw}
                return {
                    **row,
                    "links": links,
                    "anchors": [offsets(d["text"], e[3]) for e in links],
                }
            except httpx.TransportError as e:
                if attempt == 2:
                    return {**row, "error": type(e).__name__}

    with ThreadPoolExecutor(max_workers=18) as pool:
        for future in as_completed([pool.submit(call, j) for j in jobs]):
            append(path, future.result())


READER = "openai/gpt-4.1"


def reading_jobs(docs, writes):
    for d in docs:
        if "units" in d:
            yield d["id"], "source_control", d["text"]
        for arm in ("source", "hinted"):
            for run, row in (
                ("saved", d["outputs"][arm]),
                ("new", writes.get((d["id"], arm))),
            ):
                if row is not None and "links" in row:
                    triples = sorted(edge[:3] for edge in row["links"])
                    yield (
                        d["id"],
                        run + "/" + arm,
                        json.dumps(triples, ensure_ascii=False),
                    )


def reader_request(payload):
    return {
        "model": READER,
        "temperature": 0,
        "seed": 42,
        "max_tokens": 220,
        "provider": {"require_parameters": True},
        "messages": [
            {"role": "system", "content": PRESENT},
            {"role": "user", "content": payload},
        ],
    }


def reader_digest(payload):
    return hashlib.sha256(
        json.dumps(reader_request(payload), sort_keys=True).encode()
    ).hexdigest()


def read_graphs():
    docs = json.loads((HERE / "results.json").read_text())["documents"]
    writes = {(r["id"], r["arm"]): r for r in load(OUT / "writes.jsonl")}
    path = OUT / "reader.jsonl"
    results = {r["digest"] for r in load(path)}
    pending = {reader_digest(p): p for _, _, p in reading_jobs(docs, writes)}
    key = dotenv_values(".env", interpolate=False)["OPENROUTER_KEY"]

    def call(item):
        digest, payload = item
        for attempt in range(3):
            start = time.monotonic()
            try:
                res = httpx.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={"Authorization": "Bearer " + key},
                    json=reader_request(payload),
                    timeout=120,
                )
                res.raise_for_status()
                data = res.json()
                choice = data["choices"][0]
                return {
                    "digest": digest,
                    "reading": choice["message"]["content"],
                    "finish": choice["finish_reason"],
                    "seconds": round(time.monotonic() - start, 3),
                    "usage": data["usage"],
                    "provider": data["provider"],
                    "model": data["model"],
                    "request_id": data["id"],
                }
            except (httpx.HTTPError, KeyError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in as_completed(
            [
                pool.submit(call, item)
                for item in pending.items()
                if item[0] not in results
            ]
        ):
            append(path, f.result())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "write", "read"])
    stage = ap.parse_args().stage
    OUT.mkdir(exist_ok=True, parents=True)
    if stage == "prepare":
        prepare()
    elif stage == "read":
        read_graphs()
    else:
        docs = load(OUT / "inputs.jsonl")
        if len(docs) != 51:
            raise ValueError("Expected 51 frozen inputs")
        write_graphs(docs)
