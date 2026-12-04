#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
for mode in parse evaluate; do
  .venv/bin/python evaluation/persistence/semantic_stream.py "$mode" --manifest build/grounding-v4/manifest.json --out build/identity-v5/shared
done
