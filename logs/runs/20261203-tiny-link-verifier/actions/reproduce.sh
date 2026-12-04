#!/usr/bin/env bash
set -eu
study=logs/runs/20261203-tiny-link-verifier
mkdir -p build/tiny-link-verifier
.venv/bin/python "$study/actions/freeze.py"
shasum -a 256 -c "$study/working/inputs.sha256"
export OMP_NUM_THREADS=3
build/coref-first/maverick-env/bin/python -u "$study/actions/extract.py"
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python "$study/actions/fit.py"
build/coref-first/maverick-env/bin/python -u "$study/actions/extract.py" --profile
uv run --no-project --python 3.14 --with matplotlib==3.11.2 python "$study/reports/figures/plot.py"
