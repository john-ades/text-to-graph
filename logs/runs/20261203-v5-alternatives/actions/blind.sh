#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
r=logs/runs/20261203-v5-alternatives
o=build/v5-alternatives
shasum -a 256 -c "$r/working/cohorts.sha256"
shasum -a 256 -c "$r/working/frozen.sha256"
.venv/bin/python -B "$r/actions/streams.py" --dirs "$o"/pair-{1,2,3} --arms 4 5 local alternatives --out "$o/fresh"
