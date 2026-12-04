"""Collect the registered gates and availability of independent evidence."""
from pathlib import Path
import json

root=Path("build/identity-v5")
def read(path):
    return json.loads(path.read_text())

short=read(root/"scorecard.json")
old=read(root/"shared/review/scorecard.json")
trial=read(root/"name-trial/scorecard.json")
held=read(root/"validation-stream/review/scorecard.json")
policy=read(Path("build/grounding-v4/manifest.json"))["release"]
out={"minimum_precision":policy["minimum_pooled_precision"],"required_lower_bound":policy["minimum_lower_bound"],"independent_looks":policy["precision_looks"],"eligible_certification_looks":[],
     "certificate_status":"no separately reviewed source-balanced certification cohort","arms":{}}
for name, pred in (("5","v5"),("trial","trial")):
    mixed_supported=old["arms"]["5"]["supported"] if name=="5" else trial["shared"]["correct"]
    mixed_accepted=old["arms"]["5"]["accepted"] if name=="5" else trial["shared"]["accepted"]
    mixed_lost=old["yield"]["5"]["lost"] if name=="5" else trial["shared"]["lost"]
    stats=held["arms"][name];lost=held["yield"][name]["lost"]
    out["arms"][name]={
      "two_sentence_diagnostic_yield_preserved":short["release"]["diagnostic_yield_preserved"] if name=="5" else all(not trial[s]["lost"] for s in ("dev","locked","fresh")),
      "development_shared_correct":mixed_supported,"development_shared_accepted":mixed_accepted,"development_shared_supported_baseline_links_lost":len(mixed_lost),
      "unseen_shared_correct":stats["supported"],"unseen_shared_accepted":stats["accepted"],"unseen_shared_supported_baseline_links_lost":len(lost),
      "unseen_shared_point_target_met":bool(stats["precision"] and stats["precision"]>=policy["minimum_pooled_precision"]),
      "certified_for_release":False}
(root/"release-gates.json").write_text(json.dumps(out,indent=2))
