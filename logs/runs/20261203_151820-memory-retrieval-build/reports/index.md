# Local graph memory retrieval

The new search interface parses an English query with AMRBART and returns ranked memory objects from a published collection revision. It can return one original AMR edge, a directed event with its role bindings, or two connected edges assembled during search. Each factual answer carries source intervals and the matching occurrence IDs. [Usage and commands](../../../../README.md#search-graph-memories)

## What was tested

The acceptance corpus contains 16 English sentences from five authored source families. The Mira example was used during development. Four other source families supplied four one-fact queries, two cross-sentence join queries and three controls for role reversal, intention and negation. A separate set of four paraphrases probes passive voice, an unknown participant and lexical change. The original four one-fact queries repeat the source wording. The authored sample supports case-level conclusions. Population precision and comparisons with a trained traversal policy require a separate evaluation. [Corpus and query labels](../../../../evaluation/retrieval/cases.json) · [Evaluation code](../../../../evaluation/retrieval/evaluate.py)

The evaluation runs actual ingestion, AMRBART, identity resolution, the index worker, sparse keyword vectors, the dense encoder, ColBERT, and MiniLM against local Neo4j and Qdrant. A one-fact hit must recover the expected predicate and source delta. A two-fact hit also has to recover both bridge occurrences in the expected argument slots and the resolved entity shared between them. Each evidence interval must reproduce the original sentence exactly. Controls count any incorrectly supported fact, triple or path in the top five. The acceptance split and paraphrase split are reported separately. [Per-query scores and evidence](final.json)

| Check | Result |
|---|---|
| Supported one-fact answer in the top five | 4 of 4 |
| Supported two-fact answer in the top five, with verified bridge | 2 of 2 |
| Control queries with an incorrectly supported result | 0 of 3 |
| Additional paraphrases with a supported answer in the top five | 3 of 4 |
| Warm CPU query latency across the nine held-out queries | Median 4.16 seconds, p95 14.32 seconds |

All six positive held-out cases survived retrieval, traversal and final reranking. On the additional paraphrases, the system handled passive voice, the question “Who watered the roses?” and a reordered two-hop sentence. For “Felix led the orchestra,” the stored fact “Felix directed the orchestra” ranked fourth and was labeled `related`. The parsed query used `lead-02` and the memory used `direct-01`. The candidate was retrieved successfully and the support rule withheld an exact match. The first query in the process, the development example, took 55.39 seconds including model loading. The warm p95 is the slowest of nine observations on this machine. [Query traces](final.json)

![Positive queries retained at five retrieval stages and elapsed time for the nine held-out queries](figures/retrieval.png)

## Operational checks

- **Independent retrieval.** On a pump-startup query with procedure and episode candidates, the real sparse, dense and ColBERT channels each ranked a different item first. ColBERT retrieved the instruction to prime the inlet line. The test also checks token-level MaxSim scores against published reference values and compares batched and single-query results. [Model and index tests](../../../../tests/test_memory_search_index.py)
- **Directed paths.** The Mira query joins the thanked person to the actor of a separate repair event. Native paths preserve edge orientation when walked in reverse. A different AMR predicate sense can produce a proposed two-fact path when the other constraints bind. The result includes the differing senses and marks the path partial. Structural tests cover an unresolved identity, reversed roles, a planned event and competition among 24 possible continuations. [Traversal tests](../../../../tests/test_retrieval_graph.py)
- **Procedures and publication.** Before the first generation published, two committed source sentences were visible to the writer and search returned an empty result. After publication the CLI and HTTP API returned identical JSON for a fact with source offsets 17–35. An externally inserted procedure appeared at the next generation. Editing it preserved its logical ID and step order. A query while the edit was pending saw the entire older version. After deletion, the running watcher removed the procedure and source facts remained available. [Live HTTP and CLI receipt](live-interfaces.json)
- **ABIT hierarchy.** Appending a second passage expanded a four-sentence tree with one internal group to an eight-sentence tree with three internal groups. The stored child edges recovered all eight leaves in source order. Every interval recovered its original sentence. Reading the earlier generation still returned the original four leaves. [Two-revision tree trace and Cypher](hierarchy.json)
- **Index size.** A single 177-record generation occupied 2,968 KiB in the Qdrant collection directory. With two retained generations the same physical collection held 354 points and used 4,904 KiB. These are allocated filesystem blocks including Qdrant overhead. The initial 177-record build took 3.06 seconds after the source graph was ready. [Disk measurements](index-storage.json) · [First publication](acceptance.json)
- **Ingest-to-search delay.** With the worker running at a one-second polling interval, an appended sentence in a separate collection took 0.57 seconds from its ingest receipt to observed publication. A public episode query returned that exact delta as its first hit 2.52 seconds after the receipt. These times describe one warm append. [Append receipt and timings](final.json)

## Reproduction

All 89 tests passed with both live database test flags enabled and the installed model checkpoints. This includes the existing extraction and identity tests as well as the new graph, model, worker and public interface tests. [Full test log](../actions/regression.log)

Start the services and install the verified model weights as described in the README. Point the database environment at an evaluation instance. The command creates fresh logical collections by default. The append probe measures elapsed time from the returned ingest receipt through publication with a running worker polling every second.

```sh
uv run --locked python evaluation/retrieval/evaluate.py --measure-update \
  --output build/retrieval-results.json
TTG_TEST_NEO4J=1 TTG_LIVE_QDRANT_TESTS=1 \
  uv run --locked --extra grounding python -m unittest discover -s tests -v
```

The runtime scans eligible ColBERT vectors exactly, loads a collection's active graph records for traversal, and retains the vector points for each published generation. A change to a source rebuilds its episode hierarchy and graph projection. A mistaken AMR parse or upstream identity binding can omit evidence or give a structurally consistent wrong answer. Larger-corpus recall, latency and retention costs remain unmeasured. [Figure source](figures/render.py)
