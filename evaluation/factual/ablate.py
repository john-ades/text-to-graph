"""Measure cumulative changes on development probes using the frozen baseline noun reader."""

import argparse
import importlib.util
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from check import grade

from text_to_graph import extract_graph, mentions, senses


def run(baseline_src):
    path = baseline_src / "text_to_graph" / "mentions.py"
    spec = importlib.util.spec_from_file_location("text_to_graph.frozen_nominals", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    rows = json.loads(Path(__file__).with_name("queries.json").read_text())
    for stage in ("roles_scope", "plus_senses", "plus_nouns"):
        with ExitStack() as stack:
            if stage == "roles_scope":
                stack.enter_context(patch.object(senses, "assign", return_value=None))
            if stage != "plus_nouns":
                stack.enter_context(
                    patch.object(mentions, "classify_nouns", old.classify_nouns)
                )
            for split, doc, lang, text, queries in rows:
                if split != "dev":
                    continue
                graph = extract_graph(text, language_code=lang, word_senses=True)
                print(
                    json.dumps(
                        {
                            "stage": stage,
                            "doc": doc,
                            "results": [grade(graph, q, text) for q in queries],
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline_src", type=Path)
    run(parser.parse_args().baseline_src)
