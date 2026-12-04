#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
base=build/grounding-v4
while ps -p 41327 -o command= 2>/dev/null | rg -q 'grounding_dev.py parse'; do sleep 5; done
.venv/bin/python evaluation/persistence/grounding_dev.py evaluate --manifest "$base/manifest.json" --cache "$base/dev-parses.json" --output "$base/dev.json" > "$base/dev.log" 2>&1
.venv/bin/python evaluation/persistence/grounding_regression.py --cache build/revisable --output "$base/final-regression.json" --extended > "$base/final-regression.log" 2>&1
PYTHONPATH=evaluation/persistence .venv/bin/python -c 'import json; from revision_checks import restart_check; print(json.dumps(restart_check(4)))' > "$base/restart.log" 2>&1
TTG_TEST_NEO4J=1 .venv/bin/python -m unittest discover -s tests > "$base/final-suite.log" 2>&1
