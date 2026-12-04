#!/bin/zsh
set -eu
r=logs/runs/20261203-v5-alternatives
o=build/v5-alternatives
shasum -a 256 -c "$r/working/frozen.sha256"
zsh "$r/actions/develop.sh" > "$o/final-dev.log" 2>&1
zsh "$r/actions/windows.sh" > "$o/final-windows.log" 2>&1
zsh "$r/actions/blind.sh" > "$o/fresh.log" 2>&1
source build/grounding-v4/env.sh
export TTG_RESOLVER_VERSION=5 TTG_V5_POLICY=alternatives HF_DATASETS_DISABLE_PROGRESS_BARS=1
.venv/bin/python -B "$r/actions/verify_streams.py"
.venv/bin/python -B "$r/actions/opportunities.py"
.venv/bin/python -B "$r/actions/http_evidence_probe.py" > "$o/http.log" 2>&1
