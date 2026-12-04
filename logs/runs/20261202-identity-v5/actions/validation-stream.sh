#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
out=build/identity-v5/validation-stream
for mode in parse evaluate; do
 .venv/bin/python evaluation/persistence/semantic_stream.py "$mode" --manifest "$out/eligible.json" --out "$out"
done
.venv/bin/python evaluation/persistence/semantic_name_trial.py shared --folder "$out" --output "$out/trial.json"
.venv/bin/python evaluation/persistence/semantic_propagation.py "$out"/{v4,vprofile,v5,trial}.json --output "$out/comparison.json"
