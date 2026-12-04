#!/usr/bin/env bash
# Run from the project root with the existing project venv and pinned corpus files.
set -eu
study=logs/runs/20261203-coref-first
artifacts=build/coref-first
mkdir -p "$artifacts"
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=90 HF_HUB_DISABLE_PROGRESS_BARS=1
export NLTK_DATA="$PWD/$artifacts/maverick-env/nltk_data" OMP_NUM_THREADS=3
uv venv --allow-existing --python .venv/bin/python "$artifacts/maverick-env"
uv pip install --python "$artifacts/maverick-env/bin/python" 'maverick-coref==1.0.7' 'transformers==4.40.2' 'torch==2.6.0' 'pytorch-lightning==2.3.3' 'numpy==1.26.4' 'torchmetrics==1.4.3' 'huggingface-hub==0.36.2' 'setuptools==80.10.2'
uv pip install --python "$artifacts/maverick-env/bin/python" --no-deps 'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl'
"$artifacts/maverick-env/bin/python" -m nltk.downloader --quiet -d "$NLTK_DATA" punkt
uv venv --allow-existing --python .venv/bin/python "$artifacts/stanza-env"
uv pip install --python "$artifacts/stanza-env/bin/python" 'stanza==1.11.0' 'torch==2.6.0' 'transformers==4.46.3' 'peft==0.13.2' 'numpy==1.26.4' 'huggingface-hub==0.36.2'
.venv/bin/python "$study/actions/fetch.py"
.venv/bin/python "$study/actions/fetch_stanza.py"
.venv/bin/python "$study/actions/freeze.py"
bash "$study/actions/run.sh"
"$artifacts/stanza-env/bin/python" "$study/actions/predict_stanza.py"
.venv/bin/python "$study/actions/score.py"
.venv/bin/python "$study/actions/grounding_replay.py"
"$artifacts/maverick-env/bin/python" "$study/actions/predict.py" maverick --batch confirm
.venv/bin/python "$study/actions/freeze_pairs.py"
bash "$study/actions/pairs.sh"
.venv/bin/python "$study/actions/score_pairs.py"
uv run --no-project --python 3.14 --with matplotlib==3.11.2 python "$study/reports/figures/plot.py"
