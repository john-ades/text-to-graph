"""Render the review tables from gated, complete scorecards."""
import json
from pathlib import Path

base=Path("build/v5-alternatives")
r=json.loads((base/"release-gates.json").read_text())
label={"4":"v4","5":"Frozen v5","local":"v5 with within-source readings","alternatives":"v5 with full readings"}
def row(arm,d):
    print(f'| {label[arm]} | {d["supported"]}/{d["accepted"]} | {d["precision"]:.1%} | {d["lost_vs_v4"]} | {len(d["distinct_supported_bridges"])} | {len(d["unsupported_first_bridges"])} |')
for subset in ("archived","unseen"):
    print(f'\n### {"Four development documents" if subset=="archived" else "Six newly frozen documents"}\n')
    print('| Policy | Supported / accepted | Precision | Supported v4 targets lost | Distinct non-date, non-ID bridges | Unsupported first bridges |')
    print('|---|---:|---:|---:|---:|---:|')
    for arm,d in r["sets"][subset].items():row(arm,d)
print('\n### Supported links by new document\n')
print('| Work | v4 | Frozen v5 | Within-source readings | Full readings | Supported v4 targets lost with full readings |')
print('|---|---:|---:|---:|---:|---:|')
for group in ("pair-1","pair-2","pair-3"):
    docs=json.loads((base/group/"cohort.json").read_text())
    s=json.loads((base/"review"/group/"scorecard.json").read_text())["arms"]
    for d in docs:
        k=d["doc"]
        counts=[s[a]["supported_per_source"].get(k,0) for a in label]
        loss=sum(l[0]==k for l in s["alternatives"]["lost_vs_v4"])
        print(f'| {k} | {counts[0]} | {counts[1]} | {counts[2]} | {counts[3]} | {loss} |')
print('\n### Short windows and historical controls\n')
print('| Registered split | v4 supported / accepted | Frozen v5 | Full readings | Supported v4 targets lost |')
print('|---|---:|---:|---:|---:|')
for g,n in (("dev",30),("locked",100),("fresh",20)):
    s=json.loads((base/"review"/g/"scorecard.json").read_text())["arms"]
    cells=[f'{s[a]["supported"]}/{s[a]["accepted"]}' for a in ("4","5","alternatives")]
    print(f'| {g} ({n} works) | {cells[0]} | {cells[1]} | {cells[2]} | {len(s["alternatives"]["lost_vs_v4"])} |')
print('\n| Regression group | Frozen v5 | Full readings | Previously correct cases lost |')
print('|---|---:|---:|---:|')
for name,reg in r["regression"].items():
    print(f'| {name} | {reg["baseline"]}/{reg["total"]} | {reg["candidate"]}/{reg["total"]} | {len(reg["lost"])} |')
