# AMRBART and persistent graph evaluation

**Keep AMRBART, F-Coref and BGE on Neo4j as the default.** The pipeline preserved the native AMRs, added evidence-backed identities for five of six returning references and recovered an original entity after 10,000 distractors. GLiNER added two correct links and one wrong link on the homonym challenge. Its accepted-link precision fell below the adoption threshold.

## Sentence meaning and local references

Standalone AMRBART and production ingestion passed the source-based checks on **eight local sentences and five contrast sentences**. The parser's graph encoded **12/12** labeled predicate–participant roles. The scoring aligner recovered the corresponding text spans from parser output, and all 12 stored mention spans matched. Both outputs preserved *also* versus *only*, temporal *when* versus causal *because*, and the negation and shared watcher in “You never get tired of watching them.” All 13 native graphs and their source offsets matched on database readback. Standalone AMRBART emits sentence-local occurrences. The persistent system also emits canonical identities.

| Returning mention | Earlier passage | Expected antecedent | Production choice | Recorded reason |
|---|---|---|---|---|
| **She** amended it. | Mira filed a report. | Mira | Mira | F-Coref |
| She amended **it**. | Mira filed a report. | report | report | Sole preceding artifact in the same argument role |
| The **engineer** inspected the pump again. | An engineer inspected a pump. | engineer | engineer | Distinctive contextual description |
| The engineer inspected the **pump** again. | An engineer inspected a pump. | pump | pump | F-Coref |
| **She** returned it. | Nora borrowed a book. | Nora | Deferred | Unanchored pronoun |
| She returned **it**. | Nora borrowed a book. | book | book | Sole preceding artifact in the same argument role |

With the eight AMRs frozen and BGE active throughout, rules and retrieval recovered **2/6**, the same-role artifact rule raised that to **4/6**, and enabling F-Coref raised it to **5/6**. F-Coref supplied the link to Mira and also selected the pump, which retrieval already resolved. The full pipeline's five accepted decisions each led back to the original passage and mention. The weather expletive and the two ungrounded pronouns in “I found it” acquired zero canonical identities. [Local annotations](local.json) · [Semantic and source-evidence checks](meaning.py)

## Linking homonyms across documents

Each of four held-out streams introduced two people who share a name and have distinct scoped identifiers. Twelve later references had a known identity. Four lacked enough context to choose. Each probe arrived under a new source ID in the same collection, so F-Coref had no preceding sentence from that source. All arms received the same frozen participant graph for a given input. [Streams and gold identities](streams.json)

| Resolver | Correct links / 12 resolvable | Wrong links | Deferred / 16 | Accepted-link precision |
|---|---:|---:|---:|---:|
| Identifier, alias and lexical rules | 0/12 | 0 | 16 | — |
| Rules + F-Coref | 0/12 | 0 | 16 | — |
| Rules + F-Coref + BGE | 6/12 | 0 | 10 | 6/6 |
| Add GLiNER in an independent replay | 8/12 | 1 | 7 | 8/9 |
| Apply GLiNER to the baseline's exact shortlists | 8/12 | 2 | 6 | 8/10 |

All 12 resolvable identities appeared in the top 20 in every independent arm. No resolvable mention created a duplicate. All four pairs of trusted identifiers stayed distinct in each replay. On this challenge, the remaining errors arose in candidate selection and deferral.

GLiNER gained 16.7 percentage points of coverage. Resampling the four held-out streams gave a 95% percentile interval of 0 to 33.3 points. The score floor of 0.8 and the top-two margin of 0.3 came from two separate development streams. GLiNER linked “The caver Quinn Rose descended into an unmapped cavern” to the baker. Accepted-link precision was 88.9% in the independent replay and 80% on fixed shortlists. The coverage gain cleared the five-point target, and both precision results fell below 99%. Six correct baseline links also leave its production precision uncertain. [Resolver evaluation](compare.py)

The fixed-shortlist comparison also assigned “Avery Shaw requested a receipt” to the costume designer. The gold annotation calls for deferral. The reranker worker's first scoring request took 7.77 s and the remaining 24 took 23 ms median. Production throughput was measured in separate processes with GLiNER disabled.

## Retaining a source through 10,000 registrations

The graph first recorded “Oriole charted the brackish Kestrel estuary.” A read-only query then described the vessel without naming it. After **1, 100 and 10,000** intervening registrations, the original identity ranked **first** and the resolver selected it by its distinctive description. Following the chosen entity's stored evidence recovered the original text each time. Neo4j contained 10,000 distinct fleet identifiers on 10,000 distinct distractor entities.

The writer processed **25.5 registrations/s**, with **55.6 ms p95**, using frozen AMRs and precomputed BGE profiles. The read-only probes used the live BGE encoder. The earlier isolated-server replay measured 40.5 registrations/s and 38.1 ms p95. This workload tests retention of one distinctive target as the collection grows. The fresh-text benchmark below includes parsing and live resolution for every segment. [Scale runner](scale.py)

## Fresh-text speed on the Homebrew service

Each arm processed the same 32 distinct segments from 20 archived English sources twice. Each pass used a fresh Python process, one warm-up sentence and, for persistent ingestion, an empty collection. The runs shared a running database and the OS-managed file cache. The input order and source sequences were identical. The timed production call ends at the durable receipt. Reading those receipts back separately took 4.1 ms median and 9.7 ms p95. All 32 native segments were identical across all four passes, including their status and source-relative boundaries. [Workload and source provenance](../specialists/corpus.json)

| Public Python call | Warm segments/s | Mean per segment | Median | p95 | Process start to first result |
|---|---:|---:|---:|---:|---:|
| AMRBART `extract_graph` | 0.245 | 4.08 s | 3.28 s | 6.28 s | 9.49–9.95 s |
| Persistent `ingest` | 0.202 | 4.94 s | 4.28 s | 11.34 s | 13.51–15.60 s |

Across the two passes per arm, persistence added **0.86 s per segment on average**, a **17.5% reduction in throughput**. The first pair favored persistence by 0.49 s per segment. In the reverse-order pair, persistence took 2.21 s longer. This spread limits the precision of the overhead estimate. Median and nearest-rank p95 pool 64 observations per arm. [Paired timing runner](paired.py)

A diagnostic replay supplied the exact 32 native graphs to the production resolver in a fresh collection. Live F-Coref, BGE, candidate retrieval and durable writes together took **3.40 s total**, **106 ms per segment on average** and **204 ms p95**. All 32 readbacks matched their original segments. AMRBART accounted for most of the multi-second cost on raw text. The end-to-end estimate also reflects run-to-run variation.

| Pass in run order | Seconds for 32 | Client peak MiB | Neo4j peak MiB | Simultaneous peak MiB | System swap start → end MiB |
|---|---:|---:|---:|---:|---:|
| Parser 1 | 155.32 | 2,414 | 78 | 2,456 | 2,255 → 2,743 |
| Persistent 1 | 139.73 | 2,419 | 347 | 2,456 | 2,743 → 2,438 |
| Persistent 2 | 176.74 | 2,492 | 312 | 2,701 | 2,438 → 2,543 |
| Parser 2 | 105.91 | 3,294 | 111 | 3,317 | 2,543 → 2,851 |

The 8 GiB Apple A18 Pro ran inference on CPU with three PyTorch threads. Process RSS was sampled roughly twice per second. Neo4j was running during parser-only passes. RSS can include shared pages, and system swap also includes other applications. An earlier isolated-server run on these same 32 inputs recorded 0.331 segments/s and 4.52 s p95. The current persistent passes were slower in both throughput and tail latency. [Earlier measurements](results.json)

## What the accuracy figures cover

All **25 tests passed** on Homebrew Neo4j Community 2026.09.0, including complete readback of **121 archived AMRs**, retries, concurrent callers and transaction rollback. The two pre-existing `service-check` delta IDs and the SHA-256 digest of their complete evidence records matched before and after the evaluation.

The fidelity check compares the root, ordered nodes, edges, literal attributes, parser status, original text and offsets. Edges retain occurrence IDs so a shared participant must remain one node. The local references and homonyms have authored gold labels. The archived inputs measure fresh-text speed and fidelity. Identity accuracy on long, naturally occurring documents still needs a labeled chronological corpus.

## Reproduce

With the project's models, reranker environment and Homebrew service installed, run from the checkout.

```sh
.venv/bin/python evaluation/persistence/scorecard.py --output build/homebrew-scorecard.json
```

The runner uses the configured database, creates fresh evaluation collections and retains them for inspection. It executes the workload sequentially on CPU, records each stage under `build/`, and compares the complete contents of the existing `service-check` deltas before and after. The result file contains source passages, expected and selected identities, decision reasons, source-evidence IDs, per-input timings, model revisions and database version. [Runner](scorecard.py) · [Recorded measurements](homebrew-comparison.json)
