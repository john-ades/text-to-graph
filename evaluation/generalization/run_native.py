"""Record complete graphs, exact inputs and wall time in corpus order."""

import argparse
import csv
import json
import resource
import time
from dataclasses import asdict
from pathlib import Path

from text_to_graph import extract_graph
from text_to_graph.output import present

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--graphiti", action="store_true")
    args = parser.parse_args()
    with (
        Path(__file__).with_name("questions.tsv").open() as inputs,
        args.destination.open("w") as out,
    ):
        for row in csv.DictReader(inputs, delimiter="\t"):
            text = row["text"].replace("\\n", "\n")
            for mode in ("supplied", "auto"):
                start = time.monotonic()
                options = {"graphiti": True} if args.graphiti else {}
                g = extract_graph(
                    text,
                    language_code=row["lang"] if mode == "supplied" else None,
                    **options,
                )
                out.write(
                    json.dumps(
                        {
                            "source": row["source"],
                            "mode": mode,
                            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            "seconds": time.monotonic() - start,
                            "full": g.to_dict(),
                            "compact": asdict(
                                present(g, verbose=False, pretty_print=False)
                            ),
                        }
                    )
                    + "\n"
                )
                out.flush()
