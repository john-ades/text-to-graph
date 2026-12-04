"""Profile frozen and current extractors in alternating order on shared warm weights."""

import argparse
import importlib.util
import json
import logging
import sys
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter
from unittest.mock import patch

from text_to_graph import models, pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "patches"))
from timing import WORKLOADS


def frozen_extractor(src):
    root = src / "text_to_graph"
    # The shared provider must run exactly the frozen model code. Loading duplicate
    # checkpoints changes memory pressure on the 8 GiB benchmark machine.
    if (root / "models.py").read_bytes() != Path(models.__file__).read_bytes():
        raise ValueError("The frozen and current model providers differ")
    spec = importlib.util.spec_from_file_location("frozen_graph", root / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    sys.modules[spec.name + ".models"] = models
    spec.loader.exec_module(package)
    return sys.modules[spec.name + ".pipeline"].extract_many


def profile_call(fn, records):
    def call(*args, **kwargs):
        started = perf_counter()
        result = fn(*args, **kwargs)
        records.append(
            {
                "method": fn.__name__,
                "seconds": perf_counter() - started,
                "inputs_sha256": sha256(repr((args, kwargs)).encode()).hexdigest(),
            }
        )
        return result

    return call


def run(arms, kind):
    references = {}
    texts = WORKLOADS[kind]
    for label, extract in arms:
        for text in texts:
            references[label, text] = extract([(text, "en")])[0].to_dict()
    for batch in (1, 2):
        times = {label: [] for label, _ in arms}
        for i in range(5):
            text = texts[i % len(texts)]
            offset = i % len(arms)
            order = arms[offset:] + arms[:offset]
            for label, extract in order:
                records = []
                with ExitStack() as stack:
                    for name in ("classify_occurrences", "read_roles"):
                        fn = getattr(models, name)
                        stack.enter_context(
                            patch.object(models, name, profile_call(fn, records))
                        )
                    started = perf_counter()
                    graphs = extract([(text, "en")] * batch)
                    elapsed = perf_counter() - started
                assert all(g.to_dict() == references[label, text] for g in graphs)
                times[label].append(elapsed)
                print(
                    json.dumps(
                        {
                            "workload": kind,
                            "batch": batch,
                            "arm": label,
                            "sample": i + 1,
                            "seconds": elapsed,
                            "model_calls": records,
                        }
                    ),
                    flush=True,
                )
        for arm, samples in times.items():
            print(
                json.dumps(
                    {
                        "workload": kind,
                        "batch": batch,
                        "arm": arm,
                        "median": median(samples),
                        "p95": quantiles(samples, n=20, method="inclusive")[-1],
                    }
                ),
                flush=True,
            )


def enriched_extractor(documents):
    return pipeline.extract_many([(text, code, True) for text, code in documents])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_src", type=Path)
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    arms = [
        ("baseline", frozen_extractor(args.baseline_src)),
        ("default", pipeline.extract_many),
        ("word_senses", enriched_extractor),
    ]
    for kind in WORKLOADS:
        run(arms, kind)
