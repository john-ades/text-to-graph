# Verifying identities before updating a persistent graph

The opt-in v5 writer records the earlier passage that supports an identity before it publishes a link and updates the entity profile. On the previously examined 100-source benchmark, v5 kept all 29 supported links and deferred all five insufficient ones. The same verifier lost five supported links when two complete documents accumulated in one graph. On two previously unused news articles, v4 retained 32 supported links, v5 retained 23 and a follow-up name-boundary experiment retained 19. Both candidates failed the agreed yield requirement.

![Source-supported links and total accepted links in each evaluation](accepted-links.png)

## Paired two-sentence passages

Both arms received identical text and AMRBART parses. Each source had its own collection for this test. The 30 development and 100 earlier holdout sources were available during development. The 20 fresh passages were frozen before running v5 and balanced across literary, dialogue, factual and technical prose. Each fraction gives supported links divided by all accepted links. A source could produce several links or none.

| Sources | v4 | Phrase selection alone | Verification alone | v5 | Previously supported links lost by v5 |
|---|---:|---:|---:|---:|---:|
| 30 development | 4/6 | 4/6 | 4/4 | 4/4 | 0 |
| 100 earlier holdout | 29/34 | 29/34 | 29/29 | 29/29 | 0 |
| 20 fresh | 3/3 | — | — | 3/3 | 0 |

On the earlier holdout, v4 produced links from 22 of 100 sources and v5 from 20. Each produced 29 supported links per 100 sources. Two insufficient links came from dialogue and three from technical prose. The original exact-span-and-chain metric credited 22 links in each arm. Two development links to Warhol illustrate the difference. Both reviewers could identify the person from the passage even where the corpus geometry did not credit the decision.

Selecting a quotation improved exact target boundaries on the 29 v5 acceptances from 23 to 26. It left the number of supported links unchanged when tested alone. An earlier version of the verifier lost Theodorus and a literary pronoun. Grouping the actual F-Coref spans under the same grounded mention at both ends recovered both. Adding eligible gold antecedents to the development candidate pool left eight of nine observed opportunities represented and the four accepted decisions unchanged. This small diagnostic provides little evidence that candidate retrieval was the main bottleneck.

The 20 fresh sources used five previously unused works per genre. Only three sources produced a link, one each in dialogue, factual writing and literary prose. Both versions made exactly those same decisions. The reference implementation still needs a separately frozen, representative cohort with at least 400 independent accepting sources for the first balanced certification look. The five dialogue sources used here exhausted the unused eligible dialogue sources in the local sampler. [Paired scorecard](../../../../build/identity-v5/scorecard.json) · [Fresh manifest](../../../../build/identity-v5/fresh-manifest.json)

## Two complete documents in one graph

We interleaved 35 sentences from a Cleveland travel guide and a news story on asylum. We selected the shortest eligible pair sharing an annotated external identity before examining the outputs. The articles both mention the United States. Each arm started with an empty Neo4j collection, ingested both complete texts in source order and then received the same six controlled namesake streams. Previously computed AMRs came from the actual parser. The writer, coreference model, retrieval, transaction and profile updates ran for each arm.

| Frozen arm | Supported / accepted | Precision | Previously supported natural links lost | Controlled namesake links supported, dev + test |
|---|---:|---:|---:|---:|
| v4 | 29/32 | 90.6% | — | 3 + 6 |
| Verify profile updates only | 29/31 | 93.5% | 0 | 3 + 6 |
| v5 | 24/26 | 92.3% | 5 | 2 + 5 |

All three arms missed the opportunity to link an entity across these two documents. Seven of 31 observed external identities occupied multiple graph entities in each arm. The exact annotation comparison found one conflicting cluster per arm and no subsequent acceptances into that cluster. The initial and final counts coincided. A separate HTTP probe demonstrated one cross-source link using an explicit scoped identifier. General cross-document recall remains open.

Five v4 links supported by the travel guide disappeared in v5. They were the city in “City of Cleveland,” two subsequent mentions of Cleveland, Lake Erie, and the U.S. The stored evidence shows why. A local pair could lose to an unresolved rival, and the alternate contextual check required two distinguishing words even for a fully repeated place name. In the namesake probes, v5 also missed the railway mechanic and the guide-dog trainer. Inflected words and paraphrases weakened literal overlap with their introductions.

Two unsupported acceptances persisted in all three arms. One used “Cleveland” inside the museum name “HealthSpace Cleveland” as an antecedent for the city. The other linked “Fame” inside two occurrences of the Rock and Roll Hall of Fame's name. Those surrounding words make the institution clear while providing weak evidence that the marked fragment denotes it. Checking only whether the surrounding passages describe the same topic can reward exactly this error. [Blinded shared-graph scorecard](../../../../build/identity-v5/shared/review/scorecard.json) · [Fragmentation and conflicts](../../../../build/identity-v5/shared/comparison.json)

## What shipped in the opt-in writer

Enable the frozen writer using `TTG_RESOLVER_VERSION=5`. It retains raw Unicode offsets, primary mention IDs and a separate selected quotation. It retrieves earlier witnesses within the collection, checks scope, and compares a supported within-source antecedent with the strongest observed rival and the new-entity option when pair scores exist. Lexical and trusted-identifier paths record their own evidence. An insufficient proposed link leaves the mention available for later resolution. Verified links can update aliases and profiles. The decision history, quoted source offsets and evidence are available through the delta API.

The paired runs used the recorded implementation hashes. Minor audit changes between the paired and fresh evaluations corrected same-commit quotation bounds, exposed the lexical retrieval rival, and located older witnesses for explicit scoped IDs. The hashes for both snapshots are preserved in the run. The existing production default still applies unless v5 is explicitly selected.

All 49 tests passed with the evaluation Neo4j instance enabled. The test process emitted a driver cleanup warning on exit. A separate FastAPI request through the real parser linked “Nora [crew:R1]” to “Ariadne [crew:R1]” in another source, returned the earlier quotation, gave the same receipt on retry and respected a historical read before publication. The frozen regression set retained all previously correct targets, including nine of twelve literary targets, four disputes and all 108 scene, 37 cup, 54 transfer and 36 confirmation checks. V5 passed 25 of 29 combined controls. [HTTP receipt and supporting quotation](../../../../build/identity-v5/http.json) · [Test log](../../../../build/identity-v5/final-tests.log) · [Implementation and evaluation commands](../../../../evaluation/persistence/README.md)

## How the judgments were made

Two isolated sessions of the same model reviewed chronological source text, the target span, the earlier members of the proposed entity and available alternatives. They saw no arm names, retrieval scores or corpus labels. Both independently graded each proposed identity as `same`, `different` or `insufficient`. Only `same` counted as supported. Agreement was 43/43 on distinct short-passage decisions and 44/44 on the complete-document review. The initial links in the two full documents had no later assignment changes. Model agreement supplies development labels. A formal release claim needs independent review on the separate source-balanced cohort.

The broader GUM replay is supported by the evaluation command's `--all-sources` option. The two full documents here measure behavior on this specific mixed stream. Per-sentence writer timings exclude AMR generation, and run order and cache state differed. They serve as diagnostics. On the earlier holdout, v4's measured p95 was 411 ms and v5's was 386 ms.

## Post-freeze name-boundary experiment

We tested a separate policy in the live writer's evaluation process after inspecting the complete-document failures. Before accepting, it inspects both primary source spans for evidence that they form part of a longer name. A complete geographic name can recur in the same source when the proposed entity is the only compatible namesake. Explicit source constructions can also identify the place, as in a description of a city followed by the city's name. Across sources, the policy compares lemmatized content words against the other namesakes. Original text and offsets remain the evidence of record.

The first revision reached 28/28 on the mixed stream, recovered both controlled namesakes and deferred a supported State Department link. The earlier source named the US State Department, and the later mention identified the State Department spokesperson. The second revision retained positive, rival-beating coreference for a multiword organization explicitly used in a representative's title and matched to a geographically qualified organization name. That yielded 29/29 including every supported v4 decision on the inspected stream, with zero annotation-conflicting clusters. Seven identities still fragmented. Both readers' previously blinded judgments applied directly because every accepted packet matched a previously reviewed packet, including prior cluster members and available alternatives.

The second revision also retained 4/4, 29/29 and 3/3 on the three previously measured passage panels, 3/3 and 6/6 accepted controlled namesake decisions, and every previously correct regression target. Reusing these now-inspected sources establishes regression behavior only. The experiment is available through the evaluation driver. [First revision](../../../../build/identity-v5/name-trial/iteration-one/scorecard.json) · [Second revision](../../../../build/identity-v5/name-trial/scorecard.json) · [Experimental code](../../../../evaluation/persistence/semantic_name_trial.py)

## Independent complete-document check

After freezing the name trial, we excluded every source in the 130 original windows and the 20 fresh windows. Of 39 eligible GUM works remaining, we chose the shortest complete pair sharing an external identity. Selection used only source IDs, gold external identities and document lengths. The graph writer received only the source text and its ordinary model inputs. The new pair comprised 41 sentences from two news articles about the New Zealand flag and an Australian woman's account of imprisonment. Both articles mention the United Kingdom. This test has two previously unused sources from one genre.

| Frozen policy on the new articles | Supported / accepted | Supported v4 decisions lost | Supported cross-source links |
|---|---:|---:|---:|
| v4 | 32/32 | — | 1 |
| Verify profile updates only | 29/30 | 3 | 1 |
| v5 | 23/23 | 9 | 0 |
| Name-boundary trial | 19/19 | 13 | 0 |

Two isolated sessions of the same model independently agreed on all 71 distinct review packets. The profile-only variant accepted an ambiguous use of “Scientology” that could refer to the religion or its institution. All 32 baseline links were supported, so restricting acceptance could not improve the observed precision in this pair. The one cross-source acceptance linked identical publication-date mentions. None of the arms established the annotated United Kingdom identity across the two articles. All four ended with three fragmented external identities among 17 observed and one annotation-conflicting cluster. The initial and final counts were identical. The reviewers and the exact annotation metric assess different properties.

The full-document regression is specific enough to guide the next design. The boundary trial withheld “Mr Key” after “John Key,” the ship name “Freewinds,” and “Valeska” in “Valeska Paris.” The text supported all three. Both v5 and the trial subsequently missed references from “the ship” to Freewinds and “She” to Paris. The logged reasons include boundary rejection, insufficient contextual evidence, and an unanchored pronoun. These sequences are consistent with missed earlier mentions weakening later evidence. A counterfactual replay restoring each earlier mention individually would measure that downstream effect.

The next comparison should preserve alternative full-name, short-name, title-plus-surname and name-to-description interpretations of each mention. Require the selected interpretation to identify an earlier entity with traceable support. Test whether that keeps “Mr Key” and “the ship” while withholding “Fame” as an independent entity. Freeze new articles before scoring, measure both supported links per source and precision, and separately count genuine cross-document entity links. Further tuning against these two articles would turn them into development data.

**Release decision.** V5 remains an opt-in experiment. The boundary trial has an evaluation-only entry point. Both failed the registered requirement to preserve supported baseline links in the unseen shared graph. The first statistical precision look also needs 400 independent accepting sources, balanced across the four genres, and independent release review. The observed 23/23 and 19/19 on this pair cannot certify 99% deployment precision. [New-document scorecard and paired losses](../../../../build/identity-v5/validation-stream/review/scorecard.json) · [Release gates](../../../../build/identity-v5/release-gates.json) · [New-document cluster results](../../../../build/identity-v5/validation-stream/comparison.json)
