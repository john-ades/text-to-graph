#!/bin/sh
set -eu
out=${1:-build/revisable}
mkdir -p "$out"
export TTG_TEST_NEO4J=1 TTG_RESOLVER_VERSION=3 HF_HUB_OFFLINE=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
for arm in stock four revisable; do
    .venv/bin/python evaluation/persistence/revisions.py "$arm" --cache "$out/parses.json" --output "$out/$arm.json"
    for suite in transfer confirmation audit; do
        .venv/bin/python evaluation/persistence/revisions.py "$arm" --supplement "$suite" --cache "$out/$suite-parses.json" --output "$out/$arm-$suite.json"
    done
done
.venv/bin/python evaluation/persistence/revision_scale.py --cache "$out/parses.json" --output "$out/scale.json"
.venv/bin/python evaluation/persistence/revision_checks.py "$out"
.venv/bin/python -m unittest discover -s tests -v > "$out/suite.log" 2>&1
.venv/bin/python evaluation/persistence/revision_scorecard.py "$out" --output "$out/results.json"
