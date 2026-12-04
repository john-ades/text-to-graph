# Revisable pronoun identities

**Resolver 3 is available by setting `TTG_RESOLVER_VERSION=3` on the writer. Stock F-Coref (version 1) remains the default.** On the final eight untouched streams, the new resolver correctly handled three complete streams. All four streams with competing explicit claims ended with an active identity. The configured rollout checks require these claims to remain disputed. [Per-stage evidence, raw measurements and release checks](revision-results.json)

## Accuracy

Each stream passes only when the original pronoun has the expected state after every segment. A resolved pronoun must point to the particular entity that the gold source span introduced. Merging two competing people into one entity fails this check. Disputed requires evidence for two distinct canonical entities and zero active links.

| Entire streams correct | Stock | Four slots | Revisable |
|---|---:|---:|---:|
| Known cup-and-bowl continuations | 6/14 | 0/14 | 14/14 |
| Original authored streams | 2/48 | 1/48 | 48/48 |
| First additional set | 4/24 | 3/24 | 24/24 |
| Second additional set | 2/16 | 4/16 | 16/16 |
| Final untouched set | 1/8 | 0/8 | 3/8 |
| Independently annotated literary passages | 3/12 | 3/12 | 3/12 |

The first pass on the 48 authored streams scored 39/48. It exposed missing nominal participants in prepositional phrases and changes in AMRBART predicate senses. The first additional set initially scored 22/24 and exposed missing agent nouns. The second initially scored 8/16 and exposed two distinct people being registered as one canonical entity. The final scores for those three sets are regression results after development. The last eight streams were frozen before the final change and scored once per resolver. They share four scene prefixes, so outcomes within a scene are correlated. [Frozen final audit](revision-audit.json)

| Decision-level checks | Stock | Four slots | Revisable |
|---|---:|---:|---:|
| Both candidate IDs retained at the 48 prefixes | 0/48 | 0/48 | 48/48 |
| Identity committed at an open or disputed stage | 61/66 | 62/66 | 0/66 |
| Correct open or disputed stages | 5/66 | 4/66 | 66/66 |
| Correct on the decisive segment | 22/42 | 21/42 | 42/42 |
| Both candidate IDs retained at the final eight prefixes | 0/8 | 0/8 | 6/8 |
| Identity committed at an open or disputed stage in final audit | 7/12 | 9/12 | 6/12 |
| Correct on the decisive segment in final audit | 3/8 | 3/8 | 4/8 |
| Correct final disputes | 0/4 | 0/4 | 0/4 |

On the earlier frozen 24-passage comparison, version 3 recovered 12/16 clear pronouns, preserved all four correct stock links, and committed zero wrong links on the eight ambiguous and five ungrounded targets. Both Nora ingestion layouts recovered Nora and the book through local coreference. All six original returning references resolved, with zero spurious links on the three controls. [Original fixture](short-pronouns.json)

### What failed on fresh material

In “A dancer walked alongside a runner. He stopped,” the graph retained both people. AMRBART assigned the pronoun ARG0 of `stop-01`, but assigned “the runner” ARG1 in “Only the runner stopped.” The writer missed that claim and later accepted the dancer without exposing the dispute. The Pilar example also changed argument roles. For the kettle, the parser changed the sense of *ring* and the resolver missed the irregularly inflected verb *rang*. In the locksmith example, the aligner failed to ground “locksmith,” leaving only the teacher as a candidate. These represent concrete risks for downstream queries that treat a resolved edge as established.

The 12 prose passages use adjacent sentences from 12 novels with independent LitBank gold coreference chains. In six of the nine misses, more than one surface form matched the relevant AMR pronoun family, preventing a unique offset alignment. In the other three, the AMR lacked the expected pronoun concept. All nine lacked a graph mention at the annotated offset. This sample tests named-person antecedents in literary prose. The authors of the coreference annotations are David Bamman, Olivia Lewke and Anya Mansoor. Excerpts, annotation links, derivation and offsets accompany the fixture. [Literary fixture](revision-prose.json) · [LitBank](https://github.com/dbamman/litbank) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Performance

The Homebrew Neo4j Community server ran locally on an 8 GiB Apple A18 Pro. All three arms used the same AMRBART graphs, F-Coref weights and BGE model. The frozen timing covers warm identity resolution and durable writes for 231 segments per arm. The end-to-end timing covers 19 warm raw-text submissions per arm through AMRBART and the writer. Diagnostic readback was outside the timers. Peak RSS is the client process high-water mark. Timing used separate processes in a fixed arm order. With 19 observations the end-to-end p95 is the slowest sample.

| Resolver | Frozen p50 / p95 | Frozen segments/s | End-to-end p50 / p95 | End-to-end segments/s | Peak client RSS frozen / live |
|---|---:|---:|---:|---:|---:|
| Stock F-Coref | 109 / 203 ms | 9.21 | 1.20 / 11.06 s | 0.34 | 1.01 / 2.35 GiB |
| Unconditional four-slot F-Coref | 108 / 175 ms | 9.54 | 1.60 / 13.56 s | 0.30 | 1.27 / 2.26 GiB |
| Revisable F-Coref | 123 / 180 ms | 8.48 | 1.13 / 8.28 s | 0.44 | 1.27 / 2.83 GiB |

### Long-stream lookup

A single source accumulated intervening committed segments containing competing references. The benchmark used precomputed native AMRs and candidate mentions for filler traffic. At each checkpoint, the production writer processed the same explicit clarification five times in warm transactions that were rolled back, allowing each trial to start with the pronoun pending. Durations include resolution and transaction work before rollback. Database hits come from profiling the indexed candidate lookup.

| Intervening segments | Other pending references | Matching references returned | Lookup DB hits | Median / p95 |
|---:|---:|---:|---:|---:|
| 1 | 0 | 1 | 30 | 99 / 100 ms |
| 8 | 7 | 1 | 30 | 90 / 94 ms |
| 100 | 99 | 1 | 30 | 91 / 129 ms |
| 10000 | 9999 | 1 | 30 | 114 / 128 ms |

The live suite passed 32 tests. It covers source isolation, indistinguishable events, raw source offsets, current HTTP reads, concurrent correction and replay, and reopening dependent links. A separate authenticated Homebrew server was stopped and restarted with a disputed reference on disk. The full record matched after restart and accepted a later correction.

## Reproduce

From the repository root, run the command below with the existing model cache and a configured Neo4j connection. It creates fresh evaluation collections, retains them for inspection, and uses a disposable server for the restart check. Its output directory contains the frozen AMRs, each arm’s decisions, and the combined scorecard.

```sh
evaluation/persistence/run_revisions.sh build/revision-replay
```
