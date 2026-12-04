# Span-grounded resolver v4

Resolver v4 is available for new local ingestions. The application default is v1. The locked evaluation returned 22 correct accepted identity links out of 34 under the exact span and gold-chain test. The required pooled precision is 99%.

## Paired evaluation

The preregistered manifest uses 30 development documents and 100 held-out documents, including 25 in each of four strata. Each stream is a two-sentence window with a recurring annotated entity. Both resolvers consumed identical AMRBART parses and the same prefix at every commit. A predicted span counts once and both Unicode boundaries must match. Each primary decision to link must match the target offset and an earlier grounded mention in the same annotated chain. Unannotated spans count against precision. In particular, LitBank annotates selected entity types. These are window-level results; whole-book continuity and real-world answer precision require different evidence.

| Set and resolver | Exact spans | Mention precision | Mention recall | Correct / accepted identity links |
|---|---:|---:|---:|---:|
| dev · v3 | 74 | 46.8% (74/158) | 26.2% (74/282) | 0/3 |
| dev · v4 | 211 | 51.1% (211/413) | 74.8% (211/282) | 0/6 |
| locked · v3 | 202 | 42.4% (202/476) | 21.5% (202/940) | 7/15 |
| locked · v4 | 680 | 51.4% (680/1323) | 72.3% (680/940) | 22/34 |

![Paired development and holdout results](evaluation.png)

| Held-out genre | V3 precision / recall | V4 precision / recall | V4 correct / accepted links |
|---|---:|---:|---:|
| literary | 37.7% / 35.4% | 38.2% / 93.1% | 6/6 |
| dialogue | 56.7% / 24.9% | 63.9% / 74.7% | 7/9 |
| factual | 41.5% / 21.3% | 53.1% / 69.6% | 4/7 |
| technical | 35.0% / 12.5% | 51.7% / 63.8% | 5/12 |

[Machine-readable gates](../../../../build/grounding-v4/scorecard.json) · [Frozen manifest](../../../../build/grounding-v4/manifest.json) · [All paired decisions](../../../../build/grounding-v4/locked.json)

## Grounding and identity

The initial development candidate returned 211 exact spans among 476 proposals. Most of the avoidable extras were bare heads emitted beside their noun phrases. Publishing the head offsets on the phrase and retaining independently supported head mentions kept all 211 correct spans and reduced the output to 413. The final development candidate passed the recall, precision and known-link gates.

The 12 previously inspected LitBank regressions went from 3/12 to 12/12 observed target offsets. Nine linked to the annotated antecedent, including all three earlier successes. All four final conflicts exposed both competing identities with no active link. V4 preserved the 12 correct earlier short-pronoun links and accepted zero wrong links on the 13 ambiguity and ungrounded controls.

- Scenes fixtures matched 108/108 expected prefix states.
- Cup fixtures matched 37/37 expected prefix states.
- Transfer fixtures matched 54/54 expected prefix states.
- Confirmation fixtures matched 36/36 expected prefix states.

The held-out errors below use the same scoring rule. An exact-span failure can occur on a semantically plausible phrase with different boundaries.

- 10 · accepted span absent at exact gold offsets.
- 1 · earlier gold antecedent absent from predicted spans.
- 1 · earlier gold span present; accepted identity lacks a clean matching chain.

All ten exact-boundary misses overlapped a labeled span. One example is the accepted “Continental Army” inside the annotated “the Continental Army”. Overlap alone cannot tell whether the linked identity was correct.

The independent source-balanced certification did not run. Its first scheduled look requires 400 distinct accepting sources, with one predetermined prediction per source. The held-out evaluation failed its identity gate. The empirical holdout fraction does not establish the one-sided 99% lower bound.

[Frozen regressions](../../../../build/grounding-v4/frozen-regression.json) · [Per-error evidence](../../../../build/grounding-v4/error-analysis.json)

## Development diagnostics

With gold development span boundaries and predicted roles and identities, the resolver made 2 correct links out of 5 accepted. Only span geometry was supplied. This isolates residual problems in available antecedents, linking and the two-sentence context.

BookNLP-small alone found 136 exact spans among 146 proposals. Union with v4 added 9 correct spans and 5 false positives. BookNLP trained on LitBank and this comparison uses development documents. Neither external comparator is enabled in production.

On 12 controlled unary clauses, v4 attached the correct native participant and role ordinal in 12. The pretrained LEAMR subgraph proposed the expected participant node in 12. The native graph has one core argument on each of these clauses, so this comparison does not measure general role accuracy. The LEAMR adapter used spaCy features and singleton token spans. The separate alignment run also recorded relation and reentrancy proposals. These unary clauses contain no informative reentrancy contrast.

[Comparator revisions and model checksums](../../../../build/grounding-v4/comparators.json)

[Gold-span diagnostic](../../../../build/grounding-v4/dev-oracle.json) · [BookNLP output](../../../../build/grounding-v4/booknlp-dev.json) · [LEAMR output](../../../../build/grounding-v4/leamr-audit.json)

## Persistence and operation

The approved reset removed 346,764 TTG nodes, including 45,000 deltas in 1,404 collections. Four Nanite constraints and four independent indexes were dropped. The final application check found 0 nodes. Tests used a separate local Neo4j instance. No archive was replayed into the application.

40 tests passed. Live HTTP ingestion linked both pronouns in “She amended it.” to the correct earlier entities and returned the original receipt on replay. Reading before publication returned HTTP 404. Restart preserved the entire delta and the earlier pending view. After correction the recorded states were pending → resolved → disputed → resolved. At a 10,000-mention gap the final warm rolled-back writer probe returned one relevant reference, preserved the pre-probe state, and took 161 ms median and 225 ms p95 across five warm samples. That timing excludes AMR parsing and durable commit. On the 200 frozen holdout sentences the encoder and writer took v3 116/223 ms and v4 163/411 ms median/p95. These timings include the commit and exclude AMRBART decoding.

[Reset inventory](../actions/reset.json) · [Final application check](../../../../build/grounding-v4/database-after.json) · [10k scan](../../../../build/grounding-v4/scale.json) · [Final HTTP and rollback check](../../../../build/grounding-v4/final-probe.json) · [Test log](../../../../build/grounding-v4/verified-suite.log)

## Using v4

Install the optional model with `uv sync --locked --extra grounding` and set `TTG_RESOLVER_VERSION=4` on the writer process. The v4 reader exposes source spans, zero or more native alignments, scoped focused assertions, candidate evidence and current or historical decisions. Use `get_delta(id, as_of=order)` or `GET /v2/deltas/{id}?as_of=order` for a prefix read.

[API and Cypher examples](../../../../README.md) · [Reproduction instructions](../../../../evaluation/persistence/README.md) · [Frozen code hashes](../working/candidate.sha256)
