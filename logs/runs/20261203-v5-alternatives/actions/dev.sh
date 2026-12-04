#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
r=logs/runs/20261203-v5-alternatives
o=build/v5-alternatives/dev
.venv/bin/python -B "$r/actions/streams.py" --dirs build/identity-v5/{shared,validation-stream} --arms alternatives local --out "$o"
.venv/bin/python -B "$r/actions/streams.py" --dirs build/identity-v5/validation-stream --arms restore-ship restore-paris restore-she --out "$o"
