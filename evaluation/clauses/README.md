# Questions, embedded clauses, and lexical coverage

Run `uv run python evaluation/clauses/check.py shared` from the repository root after setting up the parser and MLX assets. Each invocation emits per-sentence JSON lines and a final summary.

| Suite | Checks |
| --- | --- |
| `shared` and `auto` | The same 88 sentences in eleven languages with supplied or detected language. The focus subset has 55 questions, reports, denials, and embedded questions. Complete readings require the expected roles, scope, and attribution. |
| `contrasts` | 49 controlled sentences in six languages. Compares directed content links and loan readings, including negative controls. |
| `transfers` | 44 literal and figurative sale and gift cases across eleven languages. The shared and contrast suites cover loans. |
| `news` | Same-sentence subordination in English, Spanish, and Italian versions of four development stories. Counts directed CONTENT and ACTIVITY pairs whose heads overlap both annotated endpoints. |
| `nominal-contrasts` | Event nouns in all eleven languages plus two uses of *review* in one English sentence. |
| `blind-nouns` | Ten eligible sentences across four separate story IDs in English, Spanish, and Italian. The sample takes the first sentence after the headline and date containing an annotated noun event in each available version. Counts event-head matches against corpus nominal annotations. |
| `coverage` | Original-language samples for every registered parser. Validates evidence offsets, token coverage, parser status, and graph references. |

Run `uv run python evaluation/clauses/timing.py` for warm single and batch latency, serialized size, and model calls on short and noun-heavy input. It checks equality with single-input output.

The news excerpts and annotations are adapted from Anne-Lyse Minard and colleagues’ NewsReader MEANTIME corpus and its Wikinews articles. Fixtures retain the article IDs, join the corpus tokens with spaces, and convert annotation anchors to character offsets. [Corpus paper](https://aclanthology.org/L16-1699/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Measured graph readings

The saved measurements include aggregate scores, model calls by stage, held-out roles, and warm serving costs. [Machine-readable results](results.json)

On the eleven-language suite, supplying the language increased complete readings from 22/88 in the original NuExtract pipeline to 64/88 with clause-aware extraction. Automatic routing increased from 19/88 to 54/88. A complete reading requires all graded roles, scope, and attribution. The table shows complete readings out of eight per language.

| Language | Automatic | Supplied |
| --- | ---: | ---: |
| English | 6 | 7 |
| French | 3 | 3 |
| Spanish | 7 | 7 |
| German | 6 | 6 |
| Arabic | 6 | 6 |
| Danish | 5 | 6 |
| Indonesian | 3 | 7 |
| Italian | 6 | 6 |
| Malay | 4 | 5 |
| Portuguese | 3 | 6 |
| Russian | 5 | 5 |

On the 55 questions, reports, denials, and embedded questions, 42 complete readings passed with the language supplied and 35 with automatic routing. Both modes produced zero unsupported assertions on this slice. The previous supplied-language pipeline passed one and produced 14 unsupported assertions.

On the 49 additional contrasts, the graph recovered 34 of 38 immediate content links with zero extra links, all six cancellation nouns, and the expected loan reading in every sentence. The separate noun minimal pairs produced 11 correct event mentions from 12 expected with zero extra predictions. The Malay evacuation example was missed.

On the 27 annotated news sentences, the graph recovered 22 of 36 directed clause links, up from four. English and Spanish each recovered 10 of 12. Italian recovered two of 12.

On the 44 sale and gift contrasts, 43 received the expected event type. The graph recovered 54 of 55 expected roles. It interpreted the German expression for “I don’t buy his story” as a purchase and emitted two extra roles. In an Arabic gift with two objects, the parser tagged the recipient’s name as an adjective and the role remained unfilled.

On ten held-out news sentences, eight of 13 predicted noun events matched annotated noun events, and 17 were annotated in total. This gives 62% precision and 47% recall for the noun reader. The corpus noun labels include some surface verbs. The scorer measures noun-reader predictions at the annotated token offsets. English, Spanish, and Italian versions of a story share content.

All 89 registered parsers completed their native-language samples. The checks verified that content tokens have word mentions, every non-whitespace source position is covered, and all graph edges have valid endpoints and source evidence. The separate six-document regression recovered all 19 participant roles and all 10 scoped projections with zero extra roles or projections.

### Warm serving cost

On an Apple A18 Pro with 8 GiB of unified memory, five warm requests per workload produced the following timings. The batch size of two repeats the same document twice in one request. Durations are per request and sizes are UTF-8 JSON bytes per graph.

| Input | Batch size | Median | p95 | Bytes per graph | Model calls per graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short loan question | 1 | 0.033 s | 0.071 s | 4,972 | 0 |
| Short loan question | 2 | 0.036 s | 0.058 s | 4,972 | 0 |
| Noun-heavy sentence | 1 | 9.749 s | 10.191 s | 18,003 | 2 |
| Noun-heavy sentence | 2 | 19.331 s | 19.445 s | 18,003 | 2 |

All timed graphs matched the single-document reference. Both model calls in the noun-heavy example classified groups of uncertain nominal occurrences.
