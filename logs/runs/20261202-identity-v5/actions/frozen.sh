#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
out=build/identity-v5/frozen
v4=build/grounding-v4
for split in dev locked; do
  extra=()
  if [[ "$split" = dev ]]; then extra=(oracle); fi
  .venv/bin/python evaluation/persistence/grounding_dev.py evaluate --manifest "$v4/manifest.json" --cache "$v4/$split-parses.json" --split "$split" --output "$out/$split.json" --arms phrase verifier 5 "${extra[@]}" > "$out/$split.log" 2>&1
done
for mode in parse evaluate; do
 .venv/bin/python evaluation/persistence/grounding_dev.py "$mode" --manifest build/identity-v5/fresh-manifest.json --cache "$out/fresh-parses.json" --split fresh --arms 4 5 --output "$out/fresh.json" > "$out/fresh-$mode.log" 2>&1
done
zsh logs/runs/20261202-identity-v5/actions/shared.sh > build/identity-v5/shared/run.log 2>&1
.venv/bin/python evaluation/persistence/semantic_propagation.py build/identity-v5/shared/v{4,profile,5}.json --output build/identity-v5/shared/comparison.json
TTG_TEST_NEO4J=1 .venv/bin/python -m unittest discover -s tests > "$out/tests.log" 2>&1
