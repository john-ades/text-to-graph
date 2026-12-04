#!/bin/zsh
set -eu
out=build/identity-v5/validation-stream
.venv/bin/python evaluation/persistence/semantic_stream_review.py --cohort "$out/cohort.json" --arm 4 "$out/v4.json" --arm profile "$out/vprofile.json" --arm 5 "$out/v5.json" --arm trial "$out/trial.json" --out "$out/review"
