"""Record the factual evaluation inputs and save a patch to reproduce its baseline."""

import argparse
import difflib
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def files(path):
    return {
        item.relative_to(path): item.read_bytes()
        for item in path.rglob("*")
        if item.is_file() and "__pycache__" not in item.parts
    }


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tree(contents):
    return digest(
        "\n".join(
            f"{name} {digest(contents[name])}" for name in sorted(contents)
        ).encode()
    )


def freeze(baseline):
    old, candidate = files(baseline), files(ROOT / "src")
    patch = []
    for key in sorted(old.keys() | candidate.keys()):
        if old.get(key) == candidate.get(key):
            continue
        patch.extend(
            difflib.unified_diff(
                candidate.get(key, b"").decode().splitlines(keepends=True),
                old.get(key, b"").decode().splitlines(keepends=True),
                fromfile=f"a/src/{key}" if key in candidate else "/dev/null",
                tofile=f"b/src/{key}" if key in old else "/dev/null",
            )
        )
    (HERE / "baseline.patch.gz").write_bytes(
        gzip.compress("".join(patch).encode(), mtime=0)
    )
    relevant = [
        HERE / "check.py",
        HERE / "queries.json",
        HERE / "corpus.py",
        HERE / "calibrate.py",
        HERE / "route_prior.py",
        HERE / "route_test.py",
        ROOT / "evaluation/patches/comparison.json",
        ROOT / "evaluation/patches/stories.json",
        ROOT / "evaluation/patches/story-audit.json",
        ROOT / "evaluation/patches/serving-results.json",
    ]
    (HERE / "manifest.json").write_text(
        json.dumps(
            {
                "baseline_src_sha256": tree(old),
                "candidate_src_sha256": tree(candidate),
                "files": {
                    str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in relevant
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline_src", type=Path)
    freeze(parser.parse_args().baseline_src)
