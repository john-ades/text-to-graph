#!/bin/zsh
set -eu
r=logs/runs/20261203-v5-alternatives
o=build/v5-alternatives
while ps -p 70476 -o command= | rg -q 'actions/final-evals.sh'; do sleep 3; done
[[ -f "$o/fresh/pair-3/alternatives.json" ]]
source build/grounding-v4/env.sh
export TTG_RESOLVER_VERSION=5 TTG_V5_POLICY=alternatives HF_DATASETS_DISABLE_PROGRESS_BARS=1
.venv/bin/python -B "$r/actions/verify_streams.py"
.venv/bin/python -B "$r/actions/opportunities.py"
.venv/bin/python -B "$r/actions/http_evidence_probe.py" > "$o/http.log" 2>&1
