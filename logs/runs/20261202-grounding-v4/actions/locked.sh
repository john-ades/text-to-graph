#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
base=build/grounding-v4
.venv/bin/python evaluation/persistence/grounding_regression.py --cache build/revisable --output "$base/candidate-regression.json" --extended > "$base/candidate-regression.log" 2>&1
.venv/bin/python evaluation/persistence/grounding_scorecard.py --manifest "$base/manifest.json" --regression "$base/candidate-regression.json" --dev "$base/dev-refined.json" --output "$base/pre-lock.json"
.venv/bin/python -c 'import json; g=json.load(open("build/grounding-v4/pre-lock.json"))["gates"]; assert all(v for k,v in g.items() if k not in {"locked","source_precision"}), g'
.venv/bin/python evaluation/persistence/grounding_dev.py parse --split locked --manifest "$base/manifest.json" --cache "$base/locked-parses.json" > "$base/locked-parse.log" 2>&1
.venv/bin/python evaluation/persistence/grounding_dev.py evaluate --split locked --manifest "$base/manifest.json" --cache "$base/locked-parses.json" --output "$base/locked.json" > "$base/locked.log" 2>&1
.venv/bin/python evaluation/persistence/grounding_scorecard.py --manifest "$base/manifest.json" --regression "$base/candidate-regression.json" --dev "$base/dev-refined.json" --locked "$base/locked.json" --output "$base/scorecard.json"
