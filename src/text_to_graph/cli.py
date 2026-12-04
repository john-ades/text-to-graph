"""Extract a native AMR graph from English prose or UTF-8 stdin."""

import argparse
import json
import sys
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from .pipeline import extract_graph
from .retrieval import MEMORY_KINDS


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("text", nargs="?", help="document text, defaults to UTF-8 stdin")
    cli.add_argument("--language", choices=["en"], default="en")
    cli.add_argument(
        "--penman",
        action="store_true",
        help="print each native graph in PENMAN notation",
    )
    cli.add_argument("--port", type=int, help="use a running local API on this port")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--ingest", action="store_true")
    mode.add_argument(
        "--search", action="store_true", help="search the published graph memory index"
    )
    cli.add_argument(
        "--k", type=int, help="maximum number of search results (default 10)"
    )
    cli.add_argument(
        "--kind",
        choices=MEMORY_KINDS,
        action="append",
        help="restrict search results to this kind (repeat for multiple kinds)",
    )
    cli.add_argument("--source-id")
    cli.add_argument("--collection", default="default")
    cli.add_argument("--sequence", type=int, default=0)
    args = cli.parse_args()
    if args.ingest and (not args.source_id or args.penman):
        cli.error("--ingest requires --source-id and returns JSON")
    if not args.ingest and (args.source_id is not None or args.sequence != 0):
        cli.error("--source-id and --sequence apply to --ingest")
    if not (args.ingest or args.search) and args.collection != "default":
        cli.error("--collection applies to --ingest and --search")
    if args.k is not None and (not args.search or not 1 <= args.k <= 100):
        cli.error("--k applies to --search and must be between 1 and 100")
    if args.search and args.penman:
        cli.error("--search returns JSON")
    if args.kind and not args.search:
        cli.error("--kind applies to --search")
    text = args.text
    if text is None:
        if sys.stdin.isatty():
            cli.error("provide English prose or pipe a UTF-8 document to stdin")
        try:
            text = sys.stdin.buffer.read().decode("utf-8")
        except UnicodeDecodeError:
            cli.error("stdin must contain UTF-8 text")

    try:
        ingest_args = {
            "text": text,
            "source_id": args.source_id,
            "collection": args.collection,
            "sequence": args.sequence,
        }
        search_args = {"text": text, "collection": args.collection, "k": args.k or 10}
        if args.kind:
            search_args["kinds"] = args.kind
        if args.search and args.port is None:
            from neo4j.exceptions import ServiceUnavailable, SessionExpired
            from qdrant_client.http.exceptions import ApiException

            from .retrieval import search_memory

            try:
                output = search_memory(**search_args)
            except (ServiceUnavailable, SessionExpired, ApiException) as exc:
                cli.exit(1, f"Memory search failed: {exc}\n")
        elif args.ingest and args.port is None:
            from .ingestion import ingest

            output = ingest(**ingest_args)
        elif args.port is None:
            document = extract_graph(text, args.language)
            output = document.to_penman() if args.penman else document.to_dict()
        else:
            client = build_opener(ProxyHandler({}))
            format_name = "penman" if args.penman else "json"
            if args.search:
                path, payload = "/v2/search", search_args
            elif args.ingest:
                path, payload = "/v2/ingest", ingest_args
            else:
                path, payload = (
                    f"/v2/graph?output={format_name}",
                    {"text": text, "language": args.language},
                )
            request = Request(
                f"http://127.0.0.1:{args.port}{path}",
                headers={"Content-Type": "application/json"},
                data=json.dumps(payload).encode("utf-8"),
            )
            with client.open(request) as response:
                output = (
                    response.read().decode("utf-8")
                    if args.penman
                    else json.load(response)
                )
    except HTTPError as exc:
        cli.exit(
            1, f"Graph API returned {exc.code}: {exc.read().decode(errors='replace')}\n"
        )
    except (RuntimeError, OSError, ValueError) as exc:
        action = "search memory" if args.search else "extract document"
        cli.exit(1, f"Could not {action}: {exc}\n")
    print(output if args.penman else json.dumps(output, ensure_ascii=False, indent=2))
