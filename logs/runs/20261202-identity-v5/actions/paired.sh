#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
base=build/identity-v5
for split in dev locked; do
.venv/bin/python evaluation/persistence/grounding_dev.py evaluate --split "$split" --manifest build/grounding-v4/manifest.json --cache build/grounding-v4/"$split"-parses.json --output "$base/$split.json" --arms phrase verifier 5 > "$base/$split.log" 2>&1
done
.venv/bin/python evaluation/persistence/grounding_regression.py --version 5 --cache build/revisable --output "$base/regression.json" --extended > "$base/regression.log" 2>&1
