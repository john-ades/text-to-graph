#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
out=build/identity-v5/name-trial
.venv/bin/python evaluation/persistence/semantic_name_trial.py shared --folder build/identity-v5/shared --output "$out/stream.json"
for split in dev locked; do
 .venv/bin/python evaluation/persistence/semantic_name_trial.py paired --folder "build/grounding-v4/$split-parses.json" --manifest build/grounding-v4/manifest.json --split "$split" --output "$out/$split.json"
done
.venv/bin/python evaluation/persistence/semantic_name_trial.py paired --folder build/identity-v5/frozen/fresh-parses.json --manifest build/identity-v5/fresh-manifest.json --split fresh --output "$out/fresh.json"
.venv/bin/python evaluation/persistence/semantic_name_trial.py regression --folder build/revisable --output "$out/regression.json"
