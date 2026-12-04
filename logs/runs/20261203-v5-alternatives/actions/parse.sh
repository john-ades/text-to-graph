#!/bin/zsh
set -eu
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
for dir in build/v5-alternatives/pair-*; do
 .venv/bin/python -B evaluation/persistence/semantic_stream.py parse --manifest build/v5-alternatives/eligible.json --out "$dir"
done
