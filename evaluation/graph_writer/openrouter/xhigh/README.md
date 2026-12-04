# Bonsai 2 27B at xhigh with GPT‑4.1 read-back

## Results

**Parser hints helped on the original English benchmark. The passage alone did better on the fresh set.** GPT‑4.1 recovered every selected meaning without an unsupported addition from five of 12 hinted benchmark graphs and three of 12 passage-only fresh graphs. Fresh text supplied directly to the same reader yielded eight of 12 complete, supported paraphrases.

Bonsai returned 75 valid graphs from 102 scored calls. All 27 other calls reached 24,576 tokens with zero visible output. Eighteen earlier budget failures produced valid graphs here, while 14 previously valid outputs hit the new limit. The two settings changed together, and each input received one scored attempt per condition. The results measure this configuration as a whole.

| Passage set | Input to Bonsai | Units encoded | Units read back | Complete, traceable, supported readings | Readings with unsupported claims |
| --- | --- | ---: | ---: | ---: | ---: |
| Benchmark | Passage | 26/47 | 21/47 | 3/12 | 4/12 |
| Benchmark | Passage and parse | 38/47 | 35/47 | 5/12 | 4/12 |
| Fresh | Passage | 14/41 | 13/41 | 3/12 | 2/12 |
| Fresh | Passage and parse | 13/41 | 9/41 | 0/12 | 4/12 |

| Request | Completed within cap | Median seconds | p95 seconds | Receipted cost |
| --- | ---: | ---: | ---: | ---: |
| Bonsai, passage | 38/51 | 194.2 | 1470.4 | $0.2366 |
| Bonsai, passage and parse | 37/51 | 357.0 | 1762.4 | $0.2892 |
| GPT‑4.1, all unique inputs | 158/158 | 1.0 | 1.5 | $0.0983 |

The run was paused and resumed. Costs sum the returned usage receipts. Any unreceipted in-flight requests interrupted by the pause are outside that sum. Request times include provider latency under concurrency. Reader calls include the saved-graph and source controls. [Full outputs, receipts, readings and scores](results.json)

On the eight GUM transfer targets the passage-only and hinted graphs fully supported 8/8 and 6/8 respectively. On the eight authored controls both scored 5/8, and on ten additional probes both scored 8/10. Each transfer score tests one selected relationship.

## Reader comparison on identical saved graphs

| Passage set | Input originally used by writer | Qwen units | GPT‑4.1 units |
| --- | --- | ---: | ---: |
| Benchmark | Passage | 26/47 | 31/47 |
| Benchmark | Passage and parse | 19/47 | 27/47 |
| Fresh | Passage | 8/41 | 11/41 |
| Fresh | Passage and parse | 7/41 | 10/41 |

In the direct-source controls, GPT‑4.1 recovered 47/47 benchmark units and 37/41 fresh units.

## Cases that distinguish graph quality from reader quality

- **Focus and topic.** Passage-only graphs changed the qualifier on `discuss` from `also` to `only` and connected `aspects → contact situation → Eegimaa language`. GPT‑4.1 recovered both readings. The hinted writer exhausted the budget on the additive passage and succeeded on the restrictive one.
- **Quantifier scope.** Both clerk graphs linked `every` and `signed` to `copy`. The passage-only version used `retain → modal → must` and the reader made signing obligatory. The hinted version used `clerk → obligation → retain` and the reader correctly recovered the duty to retain every signed copy.
- **Negation and participants.** Both graphs linked the addressee to tiredness and to watching, linked watching to `them`, and scoped `never` to tiredness. Both readings recovered “You never get tired of watching them.”
- **Dialogue.** Both *Macbeth* calls reached the generation limit. Neither yielded a usable graph connecting the heath to the meeting. In the shorter kiln dialogue both graphs connected the meeting and the ledger delivery to the kiln.

## Experiment

Bonsai received each of the 51 frozen passages twice through OpenRouter. One request contained the original text. The other also contained the same trained parser's token IDs, surface forms, parts of speech, heads and dependency labels as the archived trial. Both used the existing open-edge prompt, JSON schema, temperature zero, seed 42, xhigh effort and a combined reasoning/output budget of 24,576 tokens. The corpus covers six languages, with English accounting for 42 of the 51 passages. Language was supplied for the parser. [Frozen inputs and rubrics](../results.json) · [Writer and reader runner](../trial.py)

GPT‑4.1 paraphrased sorted head–relation–tail triples in fresh OpenRouter requests. Its inputs excluded node evidence, source text, document IDs, questions, and other readings. Direct-source controls instead supplied the original text for the 12 English benchmark and 12 fresh passages. We used the previous reader instruction, seed, temperature and 220-token output cap. Identical requests share a single response. Source controls, historical graph read-backs and new graph read-backs are labeled separately in the results. Empty graphs and truncated responses count in the reported denominators.

A single reviewer graded individual graph relationships and reader outputs against the frozen source-side units. Per-case grades give one-based unit numbers and are bound by digest to the source, rubric and reviewed artifact. A transfer case has one target and earns a point when its full relationship is supported. A complete, traceable, supported paraphrase conveys every selected unit, has a corresponding graph relationship for each, and adds no material unsupported assertion. This measures fidelity to selected meanings on these passages. Short targets do not exhaust the claims in a long passage. The reviewer could see the experimental conditions. The historical Qwen grades come from the preceding review. [Per-case grades](ratings.tsv)

## Reproduction

Place the OpenRouter key in the project-local environment file as `OPENROUTER_KEY`. From the repository root, these commands prepare the frozen inputs, run the hosted writer and reader, and build the report. The network stages resume by request digest. Rebuilding scores for newly generated outputs requires reviewing those outputs against the rubrics.

```sh
.venv/bin/python -m evaluation.graph_writer.openrouter.trial prepare
.venv/bin/python -m evaluation.graph_writer.openrouter.trial write
.venv/bin/python -m evaluation.graph_writer.openrouter.trial read
.venv/bin/python -m evaluation.graph_writer.openrouter.xhigh.report review
.venv/bin/python -m evaluation.graph_writer.openrouter.xhigh.report build
```
