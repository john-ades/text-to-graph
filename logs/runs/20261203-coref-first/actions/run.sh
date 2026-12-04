#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export NLTK_DATA="$PWD/build/coref-first/maverick-env/nltk_data"
shasum -a 256 -c logs/runs/20261203-coref-first/working/frozen-inputs.sha256
for arm in fcoref lingmess maverick maverick-boundaries; do
    interpreter=.venv/bin/python
    if [[ "$arm" == maverick* ]]; then interpreter=build/coref-first/maverick-env/bin/python; fi
    if ! test -s "build/coref-first/$arm.jsonl"; then
        HF_HUB_DISABLE_PROGRESS_BARS=1 "$interpreter" -u logs/runs/20261203-coref-first/actions/predict.py "$arm"
    fi
done
