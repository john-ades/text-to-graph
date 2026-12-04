#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export TTG_RESOLVER_VERSION=5 TTG_V5_POLICY=alternatives HF_DATASETS_DISABLE_PROGRESS_BARS=1
o=build/v5-alternatives
mkdir -p "$o/windows"
for split in dev locked fresh; do
  manifest=build/grounding-v4/manifest.json
  cache=build/grounding-v4/$split-parses.json
  if [[ "$split" = fresh ]]; then
    manifest=build/identity-v5/fresh-manifest.json
    cache=build/identity-v5/frozen/fresh-parses.json
  fi
  .venv/bin/python -B evaluation/persistence/grounding_dev.py evaluate --manifest "$manifest" --cache "$cache" --split "$split" --arms alternatives --output "$o/windows/$split.json"
done
.venv/bin/python -B evaluation/persistence/grounding_regression.py --version 5 --extended --cache build/revisable --output "$o/regression.json"
TTG_TEST_NEO4J=1 TTG_RESOLVER_VERSION=1 TTG_V5_POLICY=baseline .venv/bin/python -m unittest discover -s tests > "$o/suite.log" 2>&1
