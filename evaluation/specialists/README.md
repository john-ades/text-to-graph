# Three semantic parsers under blind reconstruction

**AMRBART was the strongest candidate for sentence-level English extraction.** Both independent readers recovered every graded meaning without an unsupported claim on 5 of 12 unseen passages. IBM’s document model achieved this on one passage and DRS-LMM on zero. Both readers passed 7 of the same 12 when given the source. This is a small, paired challenge set; it supports a choice for further development, not a document-wide accuracy estimate.

| Input on 12 unseen passages | Usable graphs | Fully encoded units, of 36 | Traceable units, GPT‑4.1 / Claude | Complete readings, GPT‑4.1 / Claude | Complete with both |
|---|---:|---:|---:|---:|---:|
| AMRBART | 12 | 18 | 15 / 17 | 5 / 5 | **5** |
| IBM document AMR | 12 | 15 | 9 / 14 | 1 / 2 | **1** |
| DRS-LMM | 4 | 0 | 0 / 0 | 0 / 0 | **0** |
| Direct source control | — | — | 31 / 34 | 9 / 9 | **7** |

A unit can bundle several requirements. DRS-LMM retained fragments of the age-and-belief sentence, including the names and the belief predicate. Its numeric value was wrong and it dropped *still*, so neither entire unit passed. Eight of its 12 unseen predictions failed strict graph conversion. Counting only its four usable outputs would hide that failure rate.

## Where the models diverged

| Passage | What the graph and the readers did |
|---|---|
| **Also / only** | AMRBART changed the modifier on the discussion event and preserved the aspects → contact situation → named Eegimaa language links. Both readers distinguished the passages. DRS-LMM encoded *only* but omitted *also*. IBM encoded both modifiers yet produced a stray polarity value, and both readers negated the additive claim. |
| **When / because** | Both AMR models linked kiln cooling with a temporal role for *when* and a causal predicate for *because*. Both readers recovered the difference. DRS-LMM emitted a temporal relation in one graph and an explanation in the other, but GPT‑4.1 rendered the causal version as temporal. |
| **Betty was thirty-eight and still believed in Santa Claus.** | AMRBART wrote 38 and attached *still* to Betty’s belief. IBM wrote 30 but kept *still*. DRS-LMM wrote 28 and dropped persistence. Both readers repeated each model’s number. This is an extraction error that a second reader cannot catch on its own. |
| **Blinking frequency and purpose** | AMRBART’s four graphs preserved the biological compulsion, eye hydration and clearing debris, innate ability without teaching, and the average of 15–20 blinks per minute. Both readers recovered all four. IBM recovered the rate and purpose, but the graph omitted what was taught in the no-teaching clause. Both readers filled it in. |
| **Never tiring of watching them** | AMRBART reused the same participant for tiredness and watching and attached negation and *ever* to tiredness. Both readers recovered the intended scene. IBM kept these roles but added modifiers to watching, which both readers turned into unsupported details. DRS-LMM assigned watching to a different entity. |
| **Every signed copy** | DRS-LMM put necessity over a structure equivalent to excluding a signed copy that the clerk fails to retain. Both readers paraphrased the restriction using *unsigned*. AMRBART attached *every*, signing and copying to the retained thing. Claude recovered the source while GPT‑4.1 described any item that had been signed and copied. The read-backs and native graph deserve separate grades. |
| **The Third Amendment** | The AMRBART graph attached both times and both manners to one quartering event. It did not pair owner consent with peace and the legally prescribed manner with war. Claude reconstructed both rules anyway. Both readers also recovered both rules from IBM despite an incorrect consent attachment. The requirement for graph evidence prevents these guesses from counting as passes. |
| **Shakespearean dialogue** | IBM’s Macbeth graph had an unknown place, a location predicate pointing to the heath, and *there* with a purpose of meeting Macbeth. The heath and *there* remained distinct, unlinked nodes. The readings inferred a much clearer scene. The two unseen Hamlet excerpts also failed the end-to-end test for all three models. |
| **CSV measurements** | No model preserved the row-to-column bindings on either unseen table. AMRBART’s short graph treated *Adelie Torgersen* as a male author and combined adjacent values into a published interval. IBM’s long graph made the species and island into people. Both DRS predictions failed strict conversion. |

AMRBART passed both fiction passages, the longer scientific passage, the short instruction and the short law. IBM’s single pass was the short instruction. **Use AMRBART as a candidate extractor for English prose where event roles and modifiers matter.** Retain document structure and use native rows, columns, headers and missing values when ingesting tables. Treat cross-turn reference, rule scope, and numeric fidelity as separate acceptance tests. This trial measures each model alone; it provides no measured gain for ensembling them.


## Archived results and operating cost

Across 165 attempts, the two AMR parsers produced usable outputs for all 54 English passages apiece. DRS-LMM produced 41 usable graphs from 57 eligible passages. AMRBART's decoder marked all 121 input segments OK. The archived figures below use automated grades and are less reliable than the directly reviewed unseen scores.

| Archived inputs | Eligible | Usable | Units credited by grader | Both readers complete and supported | Median parse time |
|---|---:|---:|---:|---:|---:|
| AMRBART, English | 42 | 42 | 90/94 | 24/42 | 5.57 s |
| IBM document AMR, English | 42 | 42 | 85/94 | 13/42 | 2.06 s |
| DRS-LMM, English | 42 | 34 | 62/94 | 8/42 | 7.58 s |
| DRS-LMM, German and Italian | 3 | 3 | 4/7 | 1/3 | 6.93 s |

IBM was fastest here. The German/Italian counts cover only three examples, and the other parsers were assessed only in English. On the two unseen CSV tables, even the direct-source readers differed on preserving anonymous row order, which was part of the frozen rubric.

Five archived Claude requests ended with a provider content filter, four with IBM graphs and one with the direct source. They remain in the denominators and are labeled as service outcomes. All 12 unseen source controls and all usable unseen graphs received both readings. The 936 distinct cached reader/grader responses referenced by the scored run carried $0.7031 in OpenRouter usage receipts. This subtotal excludes pilot requests and repeated attempts. The model files and isolated environments remain in the ignored trial cache for reproduction.

## What was measured

Each model received the passage with its punctuation, speaker labels and tabular delimiters. DRS-LMM received the entire string. IBM received the frozen ordered segments as one document through `parse_docs`. AMRBART received each segment individually and its graphs were presented in order with independent variables. Segment boundaries are simple formatting and punctuation boundaries, including separate physical lines in the archived Macbeth scene. These are measurements of these input pipelines. The comparison includes segmentation and tokenizer effects.

The 42 archived English cases and 3 German/Italian cases come from the existing frozen corpus. Twelve English excerpts were selected and their criteria and segments saved before inference. “Unseen” means new to this evaluation. Pretraining exposure is unknown. The science, fiction and instruction examples use GUM via Universal Dependencies release 2.15, dialogue uses *Hamlet*, law uses the US Constitution, and table cases preserve CSV rows from Palmer Penguins, including explicit NA values. The two table cases sample the same dataset. Case lengths vary within each genre. The archived suite additionally includes paired tables with genuinely empty cells. Each holdout genre has only two examples. [Frozen passages, provenance, segments and rubrics](corpus.json)

DRS-LMM used the authors’ tokenizer, the source-language tag, the forced DRS target, five beams, a 512-token decoding cap and strict PMB 4 SBN-to-PENMAN conversion. The original single-line SBN is saved even when conversion fails. AMRBART used unified input, five beams, its AMR start/end tokens, the authors’ explicit allowance for repeated n-grams and the authors’ native decoder, with a 1,024-token cap. Segment statuses distinguish successful decoding, repaired connectivity and backoff. A document with any failed segment does not qualify as a usable graph. IBM used its released document checkpoint, Fairseq 0.10.2 and the native default beam of one. Each reported specialist ran on CPU in a separate process after an unscored smoke test. AMRBART GPU timing and initial runs using the checkpoint’s default n-gram blocking were excluded. Two IBM dialogue exports needed a serialization fix because token metadata spanned multiple physical lines. Both were reprocessed from the same inputs with the native metadata prefix removed before PENMAN validation; the model parameters and input segments were unchanged. Times are warm per-passage wall times on an 8 GB Apple Silicon Mac and exclude initial loading or model downloads. [Model setup and pinned revisions](setup.sh) · [Parser adapters](parse.py)

The two readers saw a semantic graph plus a fixed guide to its notation. The prompt excluded source text, alignments, evidence, IDs, rubric, model name and other readings. The source-control condition used the original passage. Both used temperature zero and a 512-token cap. A separate OpenRouter model, Gemini 2.5 Flash, graded each graph and reading against numbered source-side units. Its evidence and judgments are retained for inspection. I then inspected each usable unseen graph, both readings and the direct-source controls, applying the frozen criteria. The reviewed grades determine the headline. The reviewer could see model identities. Archive aggregate scores are automated diagnostics. The grader occasionally accepted an affirmative answer to an open question, or credited a unit even while its rationale said the unit was missing. [Reader and grader prompts](read_grade.py) · [Reviewed unseen grades and reasons](unseen-review.tsv)

A unit counts as encoded only when all its parts occur with the correct relationships and force. A reader recovers a traceable unit only when that unit is also in the graph. A passage passes the main test when both readers recover every graded unit through the graph and neither adds a material unsupported claim. The stricter `both_clean_graph` metric also rejects unsupported material in the graph itself. The attempted-passage denominator includes unusable graphs. The grading accepts narrative present where the reference time is implicit. The rubric measures selected meanings, and the archive includes cases with only one target relationship. Whole-document fidelity is a stronger claim.

## Reproduction

Run from the repository root. Downloaded checkpoints and tool environments live under `build/specialists/`. The parser and review stages resume from saved rows. For an independent repeat, use a separate checkout with empty output files and the same frozen corpus. OpenRouter requests use the repository-local `OPENROUTER_KEY`. Offline score reconstruction and case inspection use only the saved outputs.

```sh
bash evaluation/specialists/setup.sh
build/specialists/env/bin/python evaluation/specialists/parse.py drs
build/specialists/env/bin/python evaluation/specialists/parse.py amr
build/specialists/ibm/bin/python evaluation/specialists/parse.py ibm
.venv/bin/python evaluation/specialists/read_grade.py source drs amr ibm
python3 evaluation/specialists/report.py
python3 evaluation/specialists/inspect_case.py "original H"
```

[All group scores](scores.json) · [Native DRS](drs.jsonl) · [Native document AMR](ibm.jsonl) · [Native sentence AMR](amr.jsonl) · [Reader responses, grade evidence and usage receipts](responses.json.gz)
