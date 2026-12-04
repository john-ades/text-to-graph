# Source-grounded identity links in v5

**The new policy stays opt-in.** Across six previously unused complete documents, the source text supported 93 of 101 accepted links (92.1%). Frozen v5 scored 67 of 74 (90.5%) and v4 scored 112 of 122 (91.8%). The candidate gained 26 supported links over frozen v5. It retained 72 of v4’s 112 supported targets, lost 40, and gained 21 that v4 missed. The gain in precision over v4 was 0.28 percentage points on this sample. The 99% precision, v4 preservation and net cross-source gain requirements all remain unmet. [Machine-readable release gates](../../../../build/v5-alternatives/release-gates.json)

![Supported and unsupported link counts across the archived and untouched sources and the number of distinct supported cross-source entities](precision-and-yield.png)

## What the writer does

Start the writer with the two environment variables below to select the new policy. The normal ingest and delta endpoints, CLI and Python client use the same policy. A passage records the selection before its first segment. An interrupted retry resumes that policy and a historical read retrieves the decision at the requested collection commit.

```sh
TTG_RESOLVER_VERSION=5 TTG_V5_POLICY=alternatives uv run --extra grounding text-to-graph-server
```

The writer considers the ways the text can identify a participant through a complete name, a short name, a title and surname, an explicitly grounded description, or a date with a known year and granularity. It retrieves earlier witnesses before truncating the candidate list, groups the supported readings by entity, and defers a choice between competing entities. Relative descriptions and name fragments have source-local search keys. An AMR `:wiki` title can retrieve a candidate. An ordinary cross-source name needs additional distinguishing evidence attached to the participant’s own clause. For a country, both sources must name and independently identify it as a country. The decision stores the chosen readings, earlier witness and Unicode offsets. [Reading and witness rules](../../../../src/text_to_graph/interpretations.py) · [Neo4j writer](../../../../src/text_to_graph/store.py)

A high-scoring pending pronoun can also be evaluated through its own earlier nominal antecedents. The new rule requires those antecedents to agree on the same person and the current pronoun to have independently scored name witnesses from at least two distinct deltas, earlier than the current decision. A dispute or a distinct supported rival leaves the mention pending. Previously recorded decisions remain available at their original commits, and subsequent explicit claims use the existing revision path. [Pronoun verification](../../../../src/text_to_graph/verification.py) · [Retry and evidence tests](../../../../tests/test_identity_alternatives.py)

## What the development trials established

A counterfactual replay restored one earlier decision at a time on the same two archived news articles. Each subsequent decision then went through frozen v5 normally. Restoring *Freewinds* at sentence 13 recovered three later ship references and raised acceptances from 23 to 27. Restoring the early *Paris* surname changed subsequent entity assignments and reduced acceptances to 20. Restoring *She* at sentence 19 recovered the next *She*, but three previously accepted references later disappeared, leaving 22. Repairing an earlier link can improve or degrade downstream decisions. [Changed targets and earlier entity origins](../../../../build/v5-alternatives/interventions.json)

The development articles exposed a wrong native encyclopedia title for Valeska Paris and inconsistent person and city labels for her surname. Source-licensed surname readings and an earlier named ship grounded later references. In the Cleveland guide, linking the predicate *city* to the named subject in “Cleveland is a culturally diverse city” avoided creating two competing graph entities for the same place. The final policy preserved all 61 supported v4 targets on the four archived works and added the United States and United Kingdom across sources. [Cleveland and asylum scorecard](../../../../build/v5-alternatives/review/shared/scorecard.json) · [Two news articles](../../../../build/v5-alternatives/review/validation-stream/scorecard.json)

Blind review of the historical windows caught a character name inside an episode title, a historical qualifier on Greece and two separately named baseball honors. A development version that required the same predicate and object also abstained on every namesake control. The final version recognizes distinguishing clause-level expressions such as *bridge foundations*, *antique clocks* and *blind pedestrians*. It kept every previously supported v4 and frozen-v5 namesake probe, accepted 4 of 6 resolvable development probes and 6 of 12 test probes, and made zero wrong links. These corrections were completed before the first held-out writer run. [Namesake control receipts](../../../../build/v5-alternatives/occupation-controls.json) · [Frozen implementation](../working/frozen.sha256)

## Evaluation

The six held-out GUM works were disjoint from the previous source manifests. Three pairs were selected in advance using external identity annotations and document lengths, including a technical work and a work of fiction. The selection deliberately provided opportunities for cross-source linking. The writer received only the original prose and installed model outputs. The four policies each processed the same 204 sentences, interleaving each pair into one growing, isolated collection. All 203 distinct sentence texts had a successful cached parse. Neo4j verified all 816 source delta commits and continuous passage sequences across the twelve collections. [Cohort hashes](../working/cohorts.sha256) · [Verified Neo4j sequences](../../../../build/v5-alternatives/committed-streams.json)

Two separate sessions of the same model judged a blinded union of initial acceptances. Each packet included the exact marked target, the source prefix and all earlier mentions assigned to the proposed entity as of that decision. Only a supported identity across the whole cluster counted. The reviewers agreed on 248 of 255 distinct held-out judgments. A third blinded session adjudicated the seven differences. All three held-out pairs had the same initial and final annotation-based cluster counts. These enriched works and correlated model reviewers provide diagnostic point estimates. Independent release certification starts at 400 accepting sources balanced across the specified genres. [Adjudicated disagreements](../../../../build/v5-alternatives/review/pair-1/adjudicated.json) · [Certification protocol](../../../../evaluation/persistence/semantic_scorecard.py)

### Four development documents

| Policy | Supported / accepted | Precision | Supported v4 targets lost | Distinct non-date, non-ID bridges | Unsupported first bridges |
|---|---:|---:|---:|---:|---:|
| v4 | 61/64 | 95.3% | 0 | 0 | 0 |
| Frozen v5 | 47/49 | 95.9% | 14 | 0 | 0 |
| v5 with within-source readings | 73/73 | 100.0% | 1 | 0 | 0 |
| v5 with full readings | 77/77 | 100.0% | 0 | 2 | 0 |

### Six newly frozen documents

| Policy | Supported / accepted | Precision | Supported v4 targets lost | Distinct non-date, non-ID bridges | Unsupported first bridges |
|---|---:|---:|---:|---:|---:|
| v4 | 112/122 | 91.8% | 0 | 1 | 0 |
| Frozen v5 | 67/74 | 90.5% | 45 | 0 | 0 |
| v5 with within-source readings | 92/100 | 92.0% | 40 | 0 | 0 |
| v5 with full readings | 93/101 | 92.1% | 40 | 1 | 0 |

### Supported links by new document

| Work | v4 | Frozen v5 | Within-source readings | Full readings | Supported v4 targets lost with full readings |
|---|---:|---:|---:|---:|---:|
| GUM_bio_dvorak | 25 | 21 | 10 | 10 | 16 |
| GUM_textbook_entrepreneurship | 9 | 6 | 6 | 6 | 3 |
| GUM_bio_jerome | 14 | 7 | 25 | 25 | 4 |
| GUM_fiction_error | 44 | 14 | 27 | 27 | 17 |
| GUM_bio_byron | 14 | 13 | 17 | 18 | 0 |
| GUM_news_taxes | 6 | 6 | 7 | 7 | 0 |

### Short windows and historical controls

| Registered split | v4 supported / accepted | Frozen v5 | Full readings | Supported v4 targets lost |
|---|---:|---:|---:|---:|
| dev (30 works) | 4/6 | 4/4 | 5/5 | 0 |
| locked (100 works) | 29/34 | 29/29 | 35/35 | 0 |
| fresh (20 works) | 3/3 | 3/3 | 5/5 | 0 |

| Regression group | Frozen v5 | Full readings | Previously correct cases lost |
|---|---:|---:|---:|
| prose | 9/12 | 10/12 | 0 |
| audit | 20/20 | 20/20 | 0 |
| controls | 25/29 | 25/29 | 0 |
| scenes | 108/108 | 108/108 | 0 |
| cup | 37/37 | 37/37 | 0 |
| transfer | 54/54 | 54/54 | 0 |
| confirmation | 36/36 | 36/36 | 0 |

The three window splits retain their earlier experiment names. All 150 windows were historical regression material for this run. The six newly frozen complete works supplied the untouched comparison. The within-source arm runs the new local rules and keeps baseline verification for cross-source candidates. The full arm added one supported held-out decision over that ablation, linking Italy. [Window scorecards for 30](../../../../build/v5-alternatives/review/dev/scorecard.json), [100](../../../../build/v5-alternatives/review/locked/scorecard.json) and [20 works](../../../../build/v5-alternatives/review/fresh/scorecard.json)

## Why the new documents fell short

**One split name cost 16 supported decisions in the Dvořák biography.** The heading said *Antonín Dvořák* and the lead introduced *Antonín Leopold Dvořák*. The graph created separate people. Twelve later surname mentions encountered both as supported rivals, and four previously correct pronouns lacked an anchor. The accompanying textbook exposed the opposite failure. Three hotel-industry mentions joined a cluster that began with an unspecified industry in an example. Reusing that first mistake produced three unsupported acceptances. [First pair and adjudicated errors](../../../../build/v5-alternatives/review/pair-1/scorecard.json)

**A repeated name can identify an unresolved historical question.** The Jerome biography says that the identification of Bonosus with another man of that name is uncertain. The candidate nevertheless accepted an identity on name repetition. It also twice linked the adjective *Christian* across moral life, concepts and friends. In the fiction work, the policy lost 17 supported v4 targets. The paired work-level counts show how the biography’s gains masked losses in the fiction. [Second pair](../../../../build/v5-alternatives/review/pair-2/scorecard.json)

**Country evidence transferred selectively.** The candidate linked Italy across the Byron biography and the tax article. V4’s one supported cross-source identity instead linked two mentions of God in the second pair. The candidate retrieved that earlier entity and deferred on the evidence requirement. Consequently, the net gain over the stronger baseline was zero. In the first pair, *New York City* was created in the biography, while *New York* in the textbook lacked an exact writer span for the annotated city. The candidate’s remaining two unsupported acceptances were a degree modifier, *more*, and an ambiguous use of *Cambridge* for the city or university. [Third pair](../../../../build/v5-alternatives/review/pair-3/scorecard.json) · [Recurring annotated identities and retrieval outcomes](../../../../build/v5-alternatives/annotated-opportunities.json)

The largest measured opportunity for the next trial is a middle-name expansion grounded in a document’s heading and biographical lead. It can be tested against distinct relatives or namesakes who share the same first and last names. The precision failures call for paired controls on hypothetical versus specific groups, adjective-only mentions, and passages that explicitly question an identity. These six works now belong to development evidence. A further transfer estimate needs another source-disjoint cohort.

## Verification and reproduction

All 61 tests passed with the isolated Neo4j instance enabled. A separate FastAPI smoke test ran the real parser and encoders, linked *United Kingdom* in two sources, verified the earlier quotation, returned the identical receipt on retry, and returned HTTP 404 before publication. The test process emitted the existing driver-cleanup warning on exit. The isolated evaluation server was shut down after its receipts were verified. [Full test log](../../../../build/v5-alternatives/suite.log) · [HTTP evidence](../../../../build/v5-alternatives/http.json) · [Frozen evaluation commands](../actions/frozen-evaluation.sh) · [Packet builder](../actions/packets.py) · [Scoring commands](../actions/score.py)

## Dvořák model replay

AMRBART extracted both *Antonín Dvořák* in the heading and *Antonín Leopold Dvořák* in the opening sentence as people, preserving every name token. On the exact text given to F-Coref, the pinned model proposed both names at their correct character offsets and placed neither in a coreference cluster. The heading was already first in the resolver’s candidate list for the opening name. Without a model link or an exact name match, the writer created a second person. V4, frozen v5 and the experimental v5 policy all made that decision. [Saved parses](../../../../build/v5-alternatives/pair-1/parses.json) · [Experimental v5 decisions](../../../../build/v5-alternatives/fresh/pair-1/alternatives.json) · [New-name rule](../../../../src/text_to_graph/identity.py#L264)

By the first later surname, F-Coref grouped the heading, *he*, *Dvořák* and *his* together. Frozen v5 accepted the link to the heading. Experimental v5 deferred because both stored people supplied evidence for the same surname. In separate model-only checks, preserving a heading break, removing *Leopold*, removing the pronunciation and dates, or removing accents from both written names each left the opening pair unlinked. These checks explain the observed decisions on this passage. Their effect on graph-wide precision or yield would require a separate evaluation. [Raw replay and altered inputs](../../../../build/v5-alternatives/dvorak-coreference-diagnostic.json) · [Frozen v5 decisions](../../../../build/v5-alternatives/fresh/pair-1/5.json) · [Competing-entity rule](../../../../src/text_to_graph/interpretations.py#L639) · [F-Coref output format](https://github.com/shon-otmazgin/fastcoref)

![F-Coref gave the heading and first later surname a positive pair score and clustered them together. Every tested variation of the opening pair remained unlinked.](dvorak-coreference.png)
