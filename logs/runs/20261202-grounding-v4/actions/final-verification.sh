#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
base=build/grounding-v4
while [[ ! -s "$base/scorecard.json" ]]; do sleep 10; done
.venv/bin/python evaluation/persistence/grounding_scorecard.py --manifest "$base/manifest.json" --regression "$base/frozen-regression.json" --dev "$base/dev-frozen.json" --locked "$base/locked.json" --output "$base/scorecard.json"
TTG_RESOLVER_VERSION=4 PYTHONPATH=evaluation/persistence .venv/bin/python logs/runs/20261202-grounding-v4/actions/final_probe.py > "$base/final-probe.log" 2>&1
TTG_TEST_NEO4J=1 .venv/bin/python -m unittest discover -s tests > "$base/verified-suite.log" 2>&1
PYTHONPATH="$base/leamr:$base/amr-utils" .venv/bin/python evaluation/persistence/grounding_leamr.py --cache build/revisable/audit-parses.json --params "$base/leamr/ldc+little_prince.subgraph_params.pkl" --relation "$base/leamr/ldc+little_prince.relation_params.pkl" --reentrancy "$base/leamr/ldc+little_prince.reentrancy_params.pkl" --output "$base/leamr-audit.json" > "$base/leamr-serial.log" 2>&1
