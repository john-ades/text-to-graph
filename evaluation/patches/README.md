# Multilingual extraction patches

The comparison uses the local 4-bit NuExtract3 checkpoint at revision `29c38269f94054282bf9ea97a20dfc6bb8bbefea`. The comparison unit is one original-language input under the same routing mode in both revisions. Each paired case includes the observed before/after wall time. Those single observations include parser loading and run order. Repeated serving measurements are reported separately.

## Evaluation sets

The 88 shared cases, transfer and loan contrasts, news links, and noun cases reuse the previous graders. The 16 authored development contrasts add examples of mentioned language, belief, literal transfers, attribution, and an announcement about a refusal. These contrasts guided repair of the Spanish first-person purchase lemma and a Danish parser attachment for gift recipients. Reported and refused actions have separate scope.

The unseen set takes eight previously unused parallel MEANTIME story IDs, ordered by the SHA-256 of the article ID after excluding the eight stories in the earlier news and noun evaluations. For each English, Spanish, and Italian version it uses the first eligible body sentence with a same-sentence subordinate event link and the first with an annotated noun event. Identical selections count once. This gives 32 sentences. The translations are related observations. [MEANTIME corpus](https://aclanthology.org/L16-1699/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Direct-link recall requires a single `CONTENT` or `ACTIVITY` edge matching both annotated endpoints. The scoped-path score follows those directed edges and checks child scope at each hop. A refusal keeps the exchange embedded. Noun predictions match source token offsets. The supplementary noun denominator excludes the predicative adjective *públicos* and the verbal expression *fa capo* in the held-out stories, and the three surface verbs identified in the earlier noun sample. The raw corpus denominator is reported alongside it.

The audit compares polarity and participant direction where a generated event aligns with a corpus event carrying the corresponding annotation. Speaker mismatches use annotated PropBank Arg0 spans for reporting events. Unannotated edges require individual review. The six existing held-out documents independently test expected roles and projections.

## Sentence results

The same 4-bit model ran on both sides. All 24 previously incomplete supplied-language graphs passed. Automatic routing recovered 33 additional complete graphs. None of the previously passing shared cases regressed. In the 55-question and embedded-clause subset, complete readings rose from 42 to 55 with the language supplied and from 35 to 55 with automatic routing. The grader detected zero unsupported assertions in that subset in either revision. [Per-sentence scores and errors](comparison.json)

| Language (8 cases each) | Supplied before | Supplied after | Auto before | Auto after |
| --- | ---: | ---: | ---: | ---: |
| English | 7 | 8 | 6 | 8 |
| French | 3 | 8 | 3 | 8 |
| Spanish | 7 | 8 | 7 | 8 |
| German | 6 | 8 | 6 | 8 |
| Arabic | 6 | 8 | 6 | 8 |
| Danish | 6 | 8 | 5 | 8 |
| Indonesian | 7 | 8 | 3 | 7 |
| Italian | 6 | 8 | 6 | 8 |
| Malay | 5 | 8 | 4 | 8 |
| Portuguese | 6 | 8 | 3 | 8 |
| Russian | 5 | 8 | 5 | 8 |
| **Total** | **64** | **88** | **54** | **87** |

Exact language selection on the 88 sentences improved from 77 to 87. On *Rina meminjamkan peta kepada Dedi*, Malay and Indonesian tied on grammatical evidence and produced different readings. The automatic route stayed tentative and omitted the loan. Across 28 separate short routing inputs, correct language selections rose from 16 to 20. All six paragraphs in three mixed-language inputs retained correct source intervals in both arms.

The 16 authored development contrasts improved from 2 to 16 complete graphs with the language supplied, and from 2 to 15 with automatic routing. The remaining automatic failure was the Danish gift *Eva gav Jens en bog*, routed to Spanish. In the German tests, *Lea kauft Paul die Ausrede nicht ab* produced negative belief with Lea as believer and the excuse as content. *Lea kauft Paul die Uhr für 90 Euro ab* retained the purchase and bound Lea as buyer.

## Clauses and transfers

On the original news set, direct links increased from 22/36 to 27/36 and valid scoped paths from 22/36 to 29/36. English and Spanish each retained 10/12. Italian improved from 2/12 to 7/12 direct and 9/12 through scoped paths. In General Motors’ announcement, the chain passes through the creditors’ refusal before reaching the exchange. The exchange remains embedded. The three Italian pairs still missing through any valid path were *determinare → sorte*, *accordo → compromessi*, and *piano → risollevare*.

The older 49 constructed contrasts improved from 34/38 to 38/38 expected links with zero extra event-content links. French *dit qu’Inès demande si…* had been split into two parser sentences. Repeated Russian *ли* marked two coordinated activities inside one question. The contrasting independent clause introduced by *а* stayed outside that question. All 49 loan decisions remained correct.

Transfer readings improved from 43/44 to 44/44, and expected role recovery from 54/55 to 55/55. Extra transfer roles fell from two to zero. On the three supplementary German controls, correct graphs rose from 2/3 to 3/3. The negated bicycle purchase and the publisher buying a story retained their literal readings. The bare purchase of a story, with both readings plausible, retained the predicate with its meaning unresolved.

## Noun classification

On 12 controlled noun cases the reader went from 11/12 annotated events with 11 predictions to 12/12 with 12 predictions. Counting durations as measurements prevented *deux heures* and *dua jam* from becoming events. In the earlier 10 news sentences, precision rose from 8/13 (61.5%) to 13/18 (72.2%). Raw recall rose from 8/17 to 13/17, or 8/14 to 13/14 after excluding the three surface verbs.

On 23 development batches, full labels matched 23 annotated events out of 37 predictions. The compact response matched 25 out of 33. Median batch time was 4.07 s for full labels and 4.41 s for compact labels. Compact labels were selected for their accuracy and are decoded back to the graph’s original labels. Every eligible occurrence still receives a result. The format study used the development candidate groups before the final duration exclusion.

Across the 385 paired case evaluations (including the same texts in different modes), 100 became correct, 245 stayed correct, 40 still failed, and zero changed from passing to failing. Neither run had an unavailable extraction stage. Individual facts still regressed inside cases that already failed, as the independent news audit shows.

## Unseen news stories

On the 32 reserved sentences, matching noun events increased from 31 to 38 while total noun predictions fell from 76 to 73. Raw noun precision rose from 40.8% to 52.1%, and recall from 57.4% to 70.4% (54 annotated events). With two non-nominal corpus labels excluded, recall rose from 59.6% to 73.1% (52). The English sentence about the congressional proposal lost *proposal* as a noun event while correctly dropping *October*. The independent clause-link gain was smaller than on the development stories.

| Unseen news measure | Before | After |
| --- | ---: | ---: |
| Direct links | 17/30 | 18/30 |
| Valid scoped paths | 18/30 | 19/30 |
| Opposite polarity on aligned, comparable events | 2/62 | 2/66 |
| Agent mismatches on comparable roles | 5/27 | 5/29 |
| Speaker mismatches within those roles | 1/5 | 1/7 |
| Derived fact edges emitted | 0 | 0 |

Manual review of report-content edges found an unsupported relationship in 1 of 12 candidate edges, up from 0 of 8. The extractor treated *venerdì* (Friday) as something General Motors announced. The day actually indicates when GM made its announcement. Both revisions also assigned the Italian relative pronoun *che* as a speaker. Agent scores measure overlap with the annotated Arg0 and can include incomplete spans as well as wrong participants. The news texts produced no derived fact edges to assess for direction. The separate six-document projection check exercises that behavior directly.

## Serving cost and regression checks

Both revisions ran on the same Apple A18 Pro with 8 GiB of memory. The first short request in a new process took 9.037 s before and 9.020 s after. The first calls on the three noun-heavy texts took 15.107, 7.732, and 9.347 s before, and 14.993, 7.649, and 9.594 s after. They share a process with the short test. [Timing samples, routing controls and regression results](serving-results.json)

| Warm workload | Batch | Median before → after | p95 before → after |
| --- | ---: | ---: | ---: |
| Short question | 1 | 40.4 → 37.8 ms | 78.1 → 103.2 ms |
| Short question | 2 | 39.8 → 38.9 ms | 56.9 → 57.0 ms |
| Three rotating noun-heavy sentences | 1 | 8.972 → 9.258 s | 9.952 → 10.677 s |
| Three rotating noun-heavy sentences | 2 | 17.592 → 19.885 s | 19.175 → 21.817 s |

Short requests used zero model calls. The three noun-heavy graphs used two, one, and two calls in each revision. Short graphs grew from 4,972 to 5,004 serialized bytes. Noun-heavy graphs measured 18,003, 15,786, and 16,298 bytes before the patch and 18,003, 15,786, and 17,302 after. All timed single and ordered batch graphs matched within each revision. Each warm statistic uses five requests, so its p95 is sensitive to individual runs.

The six held-out documents retained 19/19 expected roles and 10/10 expected scoped projections, with zero extra roles or projections. All three identity checks passed on both sides. The full test suite passed all 55 tests, including the Python, CLI, HTTP, and batch regressions. All 89 registered parsers passed their source-coverage samples in both revisions. This check verifies aligned tokens, mentions and graph references. The eleven-language suite measures semantic accuracy.

## Reproduce

Run from the project root with the local parsers and model weights installed. The baseline captures the working extractor immediately before these changes, including the earlier NuExtract migration. To recreate it in a clean checkout of this candidate, apply the bundled reverse diff to a copy.

```sh
mkdir -p build/patch-baseline
cp -R src build/patch-baseline/
(cd build/patch-baseline && gzip -dc ../../evaluation/patches/baseline.patch.gz | patch -E -p1)
```

Set the model directory explicitly so both arms load the same checkpoints. Run the revisions sequentially on the same machine.

```sh
export TEXT_TO_GRAPH_MODEL_DIR="$PWD/.cache/text-to-graph"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
suites="fresh fresh-auto literal-controls shared auto news transfers contrasts nominal-contrasts blind-nouns stories"
for suite in ${=suites}; do
  PYTHONPATH="$PWD/build/patch-baseline/src" .venv/bin/python evaluation/patches/run.py build/patches/before "$suite"
  .venv/bin/python evaluation/patches/run.py build/patches/after "$suite"
done
.venv/bin/python evaluation/patches/score.py build/patches ${=suites}
.venv/bin/python evaluation/patches/timing.py
.venv/bin/python evaluation/clauses/check.py coverage
.venv/bin/python evaluation/held_out.py
.venv/bin/python -m unittest discover -s tests
```

The shell example uses zsh. The timing run includes the first request for each text, followed by five warm requests at batch sizes one and two. The noun-heavy workload rotates three sentences. The runner checks ordered single/batch graph equality.
