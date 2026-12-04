"""Generate the local implementation and evaluation report from verified artifacts."""
import json
import re
from pathlib import Path
from statistics import median
from math import ceil

root=Path(__file__).resolve().parents[4]
base=root/"build/grounding-v4"
report=Path(__file__).parent
def data(name): return json.loads((base/name).read_text())
def p(x): return f"{x:.1%}"
score=data("scorecard.json")
frozen=data("frozen-regression.json")
oracle=data("dev-oracle.json")
book=data("booknlp-dev.json")["counts"]
leamr=data("leamr-audit.json")
err=data("error-analysis.json")
probe=data("final-probe.json")
reset=json.loads((report.parent/"actions/reset.json").read_text())
post=data("database-after.json")
restart=json.loads((base/"restart-final.log").read_text().splitlines()[-1])
tests=(base/"verified-suite.log").read_text()
assert re.search(r"^OK$",tests,re.M)
num_tests=re.search(r"Ran (\d+) tests",tests)[1]
lines=["# Span-grounded resolver v4","",f"Resolver v4 is available for new local ingestions. The application default is v1. The locked evaluation returned {score['locked']['all']['4']['counts'].get('correct',0)} correct accepted identity links out of {score['locked']['all']['4']['counts'].get('accepted',0)} under the exact span and gold-chain test. The required pooled precision is 99%.","","## Paired evaluation","","The preregistered manifest uses 30 development documents and 100 held-out documents, including 25 in each of four strata. Each stream is a two-sentence window with a recurring annotated entity. Both resolvers consumed identical AMRBART parses and the same prefix at every commit. A predicted span counts once and both Unicode boundaries must match. Each primary decision to link must match the target offset and an earlier grounded mention in the same annotated chain. Unannotated spans count against precision. In particular, LitBank annotates selected entity types. These are window-level results; whole-book continuity and real-world answer precision require different evidence.","","| Set and resolver | Exact spans | Mention precision | Mention recall | Correct / accepted identity links |","|---|---:|---:|---:|---:|"]
for name in ("dev","locked"):
    for v in ("3","4"):
        s=score[name]["all"][v]; c=s["counts"]
        lines.append(f"| {name} · v{v} | {c['exact']} | {p(s['precision'])} ({c['exact']}/{c['predicted']}) | {p(s['recall'])} ({c['exact']}/{c['gold']}) | {c.get('correct',0)}/{c.get('accepted',0)} |")
lines += ["","![Paired development and holdout results](evaluation.png)","","| Held-out genre | V3 precision / recall | V4 precision / recall | V4 correct / accepted links |","|---|---:|---:|---:|"]
for genre in ("literary","dialogue","factual","technical"):
    a,b=[score["locked"][genre][v] for v in ("3","4")]
    lines.append(f"| {genre} | {p(a['precision'])} / {p(a['recall'])} | {p(b['precision'])} / {p(b['recall'])} | {b['counts'].get('correct',0)}/{b['counts'].get('accepted',0)} |")
lines+=["","[Machine-readable gates](../../../../build/grounding-v4/scorecard.json) · [Frozen manifest](../../../../build/grounding-v4/manifest.json) · [All paired decisions](../../../../build/grounding-v4/locked.json)","","## Grounding and identity","","The initial development candidate returned 211 exact spans among 476 proposals. Most of the avoidable extras were bare heads emitted beside their noun phrases. Publishing the head offsets on the phrase and retaining independently supported head mentions kept all 211 correct spans and reduced the output to 413. The final development candidate passed the recall, precision and known-link gates.","","The 12 previously inspected LitBank regressions went from 3/12 to 12/12 observed target offsets. Nine linked to the annotated antecedent, including all three earlier successes. All four final conflicts exposed both competing identities with no active link. V4 preserved the 12 correct earlier short-pronoun links and accepted zero wrong links on the 13 ambiguity and ungrounded controls.",""]
for name in ("scenes","cup","transfer","confirmation"):
    rows=frozen[name]
    lines.append(f"- {name.capitalize()} fixtures matched {sum(r['correct'] for r in rows)}/{len(rows)} expected prefix states.")
lines+=["","The held-out errors below use the same scoring rule. An exact-span failure can occur on a semantically plausible phrase with different boundaries.",""]
for k,v in sorted(err["locked"]["counts"].items()): lines.append(f"- {v} · {k}.")
lines+=["",f"The independent source-balanced certification did not run. Its first scheduled look requires 400 distinct accepting sources, with one predetermined prediction per source. The held-out evaluation failed its identity gate. The empirical holdout fraction does not establish the one-sided 99% lower bound.","","[Frozen regressions](../../../../build/grounding-v4/frozen-regression.json) · [Per-error evidence](../../../../build/grounding-v4/error-analysis.json)","","## Development diagnostics","",f"With gold development span boundaries and predicted roles and identities, the resolver made {sum(s['arms']['4']['counts'].get('correct',0) for s in oracle['streams'].values())} correct links out of {sum(s['arms']['4']['counts'].get('accepted',0) for s in oracle['streams'].values())} accepted. Only span geometry was supplied. This isolates residual problems in available antecedents, linking and the two-sentence context.","",f"BookNLP-small alone found {book['booknlp']['exact']} exact spans among {book['booknlp']['predicted']} proposals. Union with v4 added {book['union']['exact']-book['v4']['exact']} correct spans and {book['union']['predicted']-book['v4']['predicted']-book['union']['exact']+book['v4']['exact']} false positives. BookNLP trained on LitBank and this comparison uses development documents. Neither external comparator is enabled in production.","",f"On {len(leamr)} controlled unary clauses, v4 attached the correct native participant and role ordinal in {sum(r['v4_attached'] for r in leamr)}. The pretrained LEAMR subgraph proposed the expected participant node in {sum(r['leamr_proposes_participant'] for r in leamr)}. The native graph has one core argument on each of these clauses, so this comparison does not measure general role accuracy. The LEAMR adapter used spaCy features and singleton token spans.","","[Gold-span diagnostic](../../../../build/grounding-v4/dev-oracle.json) · [BookNLP output](../../../../build/grounding-v4/booknlp-dev.json) · [LEAMR output](../../../../build/grounding-v4/leamr-audit.json)","","## Persistence and operation","",f"The approved reset removed {sum(v['n'] for v in reset['before']):,} TTG nodes, including 45,000 deltas in 1,404 collections. Four Nanite constraints and four independent indexes were dropped. The final application check found {post['nodes']} nodes. Tests used a separate local Neo4j instance. No archive was replayed into the application.","",f"{num_tests} tests passed. Live HTTP ingestion linked both pronouns in “She amended it.” to the correct earlier entities and returned the original receipt on replay. Reading before publication returned HTTP 404. Restart preserved the entire delta and the earlier pending view. After correction the recorded states were {' → '.join(restart['states'])}. At a 10,000-mention gap the final warm rolled-back writer probe returned one relevant reference, preserved the pre-probe state, and took {probe['warm']['p50']*1000:.0f} ms median and {probe['warm']['p95']*1000:.0f} ms p95 across five warm samples. That timing excludes AMR parsing and durable commit.","","[Reset inventory](../actions/reset.json) · [Final application check](../../../../build/grounding-v4/database-after.json) · [10k scan](../../../../build/grounding-v4/scale.json) · [Final HTTP and rollback check](../../../../build/grounding-v4/final-probe.json) · [Test log](../../../../build/grounding-v4/verified-suite.log)","","## Using v4","","Install the optional model with `uv sync --locked --extra grounding` and set `TTG_RESOLVER_VERSION=4` on the writer process. The v4 reader exposes source spans, zero or more native alignments, scoped focused assertions, candidate evidence and current or historical decisions. Use `get_delta(id, as_of=order)` or `GET /v2/deltas/{id}?as_of=order` for a prefix read.","","[API and Cypher examples](../../../../README.md) · [Reproduction instructions](../../../../evaluation/persistence/README.md) · [Frozen code hashes](../working/candidate.sha256)"]
locked=data("locked.json")
timings={v:sorted(t for stream in locked["streams"].values() for t in stream["arms"][v]["seconds"]) for v in ("3","4")}
timing_text=" On the 200 frozen holdout sentences the encoder and writer took " + " and ".join(
    f"v{v} {1000*median(times):.0f}/{1000*times[ceil(.95*len(times))-1]:.0f} ms" for v,times in timings.items()
) + " median/p95. These timings include the commit and exclude AMRBART decoding."
position=next(i for i,line in enumerate(lines) if line.startswith("The approved reset"))
lines[position+2]+=timing_text
position=next(i for i,line in enumerate(lines) if line.startswith("The independent source-balanced"))
lines.insert(position,"All ten exact-boundary misses overlapped a labeled span. One example is the accepted “Continental Army” inside the annotated “the Continental Army”. Overlap alone cannot tell whether the linked identity was correct.")
lines.insert(position+1,"")
index=next(i for i,line in enumerate(lines) if line.startswith("On 12 controlled"))
lines[index]+=" The separate alignment run also recorded relation and reentrancy proposals. These unary clauses contain no informative reentrancy contrast."
lines.insert(index+2,"[Comparator revisions and model checksums](../../../../build/grounding-v4/comparators.json)")
lines.insert(index+3,"")
(report/"implementation-and-evaluation.md").write_text("\n".join(lines)+"\n")
