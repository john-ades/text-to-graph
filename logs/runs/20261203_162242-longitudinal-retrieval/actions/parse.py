import sys,json
from pathlib import Path
sys.path.insert(0,"evaluation/retrieval")
from longitudinal import parse
p=Path("logs/runs/20261203_162242-longitudinal-retrieval/working")
parse(json.loads((p/"cohort.json").read_text()),p/"parses.json")
