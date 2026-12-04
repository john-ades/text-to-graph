#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
.venv/bin/python -B logs/runs/20261203-v5-alternatives/actions/streams.py --dirs build/identity-v5/{validation-stream,shared} --arms alternatives local --out build/v5-alternatives/dev
