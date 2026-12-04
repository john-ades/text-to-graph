#!/bin/zsh
set -eu
source build/grounding-v4/env.sh
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
PYTHONPATH=evaluation/persistence .venv/bin/python -c 'import json,logging,torch; logging.getLogger("neo4j.notifications").setLevel(logging.ERROR); torch.set_num_threads(3); from revision_checks import restart_check; print(json.dumps(restart_check(4)))' > build/grounding-v4/restart-final.log 2>&1
