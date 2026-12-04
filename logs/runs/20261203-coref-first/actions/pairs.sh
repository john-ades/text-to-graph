#!/usr/bin/env bash
set -eu
export NLTK_DATA="$PWD/build/coref-first/maverick-env/nltk_data"
export OMP_NUM_THREADS=3
shasum -a 256 -c logs/runs/20261203-coref-first/working/frozen-pairs.sha256
.venv/bin/python -u logs/runs/20261203-coref-first/actions/predict.py fcoref --batch pairs
build/coref-first/maverick-env/bin/python -u logs/runs/20261203-coref-first/actions/predict.py maverick --batch pairs
