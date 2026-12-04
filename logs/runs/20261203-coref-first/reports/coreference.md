# Which model links Antonín Dvořák on the first update?

**Maverick-MES linked the two exact names on the opening update.** Given only the heading *Antonín Dvořák* and the opening sentence beginning *Antonín Leopold Dvořák*, the raw-text model placed both names in one cluster. A fresh process running that example first produced the identical cluster. When we passed those predictions through the writer’s existing mention-preparation code, the longer name had exactly one antecedent, the heading. This happened before graph candidate lookup or identity resolution. F-Coref, LingMess and Stanza all missed the opening link. [Cold replay](../../../../build/coref-first/confirm/maverick.jsonl) · [Writer-input replay](../../../../build/coref-first/writer-input.json)

The model also put an extra span spanning both adjacent names in that cluster. The writer’s exact mention alignment still recovered the intended link. The input format mattered. On the same words, Maverick’s API with explicit sentence boundaries left the two names unlinked. That boundary-aware version also missed the later surname. The current pipeline joins text segments with a single space, which is the format in which Maverick succeeded. [Original prefixes](../../../../build/coref-first/inputs.json) · [Raw predictions](../../../../build/coref-first/maverick.jsonl) · [Explicit boundaries](../../../../build/coref-first/maverick-boundaries.jsonl)

## Model-only results

| Model and input | Dvořák opening | Other biographies, exact / including wider spans, out of 14 | Wrong namesake merges out of 12 | General prose, correct / wrong linked pairs | Correct pronoun pairs out of 58 | Median seconds per prefix |
|---|---|---:|---:|---:|---:|---:|
| F-Coref, current | Missed | 3 / 6 | 1 | 34 / 0 | 26 | 0.037 |
| LingMess | Missed | 1 / 2 | 0 | 37 / 1 | 30 | 1.113 |
| Maverick-MES, raw text | **Linked** | **9 / 11** | 2 | 36 / 0 | 27 | 0.243 |
| Maverick-MES, explicit boundaries | Missed | 6 / 9 | 2 | 36 / 0 | 27 | 0.227 |
| Stanza, OntoNotes | Missed | 7 / 9 | 2 | **42 / 0** | **39** | 0.796 |

![Model comparisons on biography openings, explicit namesakes and general prose](figures/models.png)

Maverick linked *Matthew Goode* to *Matthew William Goode* and *Jared Padalecki* to *Jared Tristan Padalecki*. Its two wrong namesake links involved a younger brother and an explicitly different woman. Stanza recovered the most annotated pronoun pairs, but it put the two Dvořák names in separate singleton clusters. In general prose, raw Maverick gained three supported pairs relative to F-Coref and lost one. Stanza gained fifteen and lost seven. [Scored examples](../../../../build/coref-first/scored-pairs.json) · [Paired model scores](../../../../build/coref-first/scores.json)

## Can the model accept exact names on its own?

Both initial Maverick namesake errors used a longer phrase, such as *The subject’s younger brother, Ravi Kumar Rao*. This suggested accepting only model clusters that contained both independently grounded full names at their exact text offsets. We froze a second set of 12 matched pairs to test that idea. In each pair, both passages used the same two names in the same positions. The wording identified them as one person in one passage and as different people in the other. Six pairs repeated the spelling and six added a middle name. The labels were available only to the scorer. [Registered comparison](../actions/pairs.yaml) · [Frozen examples](../../../../build/coref-first/pairs/inputs.json)

| Exact-name acceptance | Linked the same person, out of 12 | Wrongly merged distinct people, out of 12 | Correct on both versions, out of 12 |
|---|---:|---:|---:|
| F-Coref | 9 | 9 | 0 |
| Maverick-MES | **10** | **4** | **7** |

![Correct and wrong model links on fresh matched same-person and different-person examples](figures/matched-names.png)

Maverick merged two translators even though the second sentence called one *a different translator who reviewed the first man’s work*. It also merged two men where the second was explicitly called the first man’s namesake. Three of the four false merges shared the exact same spelling, and one added a middle name. This establishes a failure of model-only exact-name acceptance even with unambiguous source wording. These deliberately balanced controls measure the failure mode. Its frequency in ordinary prose is still unknown. [All paired decisions and verbatim clusters](../../../../build/coref-first/pairs/scores.json)

## Implication for the graph

Raw-text Maverick is the strongest candidate here for resolving biographical names before graph fallback. The Dvořák replay shows that the existing mention layer can consume its decision. The distinct-person cases show why the model needs an abstention path when the text contradicts a proposed identity. For these trials, model proposals and their links were evaluated before any database write. Production currently uses F-Coref. The requirement to retain all supported baseline links and avoid new wrong namesake merges remains open.

## Scope and reproduction

The first comparison used 60 frozen inputs. Fifteen were GUM biography openings, including Dvořák, selected for a named heading followed immediately by a sentence opening with the subject’s name. Twelve were constructed namesake controls, one was the first later Dvořák surname, and 32 were two-sentence windows drawn from distinct additional GUM sources across 12 genres. Those 32 sources were disjoint from the earlier graph cohorts listed in the freezing script. Each contained a known person link. The separate 24-input test was written after the first comparison and frozen before either model saw it. Model inputs contained only prose and its ordering. [First cohort and selection](../actions/freeze.py) · [Paired controls](../actions/freeze_pairs.py) · [Input hashes](../working/frozen-inputs.sha256)

In biographies we report both exact-name matches and wider mentions that include the last name token on each side. The latter permits a name followed by dates or an appositive. We used this wider rule for namesake errors as well. General-prose scores require both predicted endpoints to match annotated person spans across the two sentences. There were 76 same-person and 181 different-person annotated pairs. Other mentions and spans fall outside that denominator. Zero errors in that column does not establish the precision of persistent graph writes. Timing used one process at a time, three CPU threads on a local 8 GB Apple A18 Pro, excluding loading and each model’s first call. [Scoring code](../actions/score.py) · [Machine-readable results](../../../../build/coref-first/scores.json)

The comparison used the production F-Coref short-mention setting, stock LingMess, the Maverick-MES OntoNotes checkpoint and Stanza’s English OntoNotes word-level checkpoint. Separate environments preserved each project’s inference dependencies. The checkpoint revisions, weight hashes, source documentation and commands are recorded with the run. [Maverick and reference weights](../../../../build/coref-first/model-files.json) · [Stanza weights](../../../../build/coref-first/stanza-files.json) · [Model documentation and search trail](../working/model-sources.md) · [Reproduction script](../actions/reproduce.sh)
