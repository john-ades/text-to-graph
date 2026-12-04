# Factual answers in multilingual graphs

## Fast default and optional word senses

With the default settings, NuExtract checks missing roles, ambiguous event nouns, and literal transfers. The extractor uses the compact noun prompt and skips lexical sense selection. Enabling `word_senses` adds dictionary context, sense IDs, and domain roles supported by a verified reading.

We replayed the 42 previously labeled factual queries across 11 supplied languages. Both modes used the same parsers, 4-bit MLX weights, and grader. The scores measure extraction with the language supplied on these known questions. [Paired answers in baseline, default, and opt-in order](fast-default-answers.jsonl) · [Scores by language and query family](fast-default-results.json)

| On 42 factual queries | Frozen baseline (v4) | Fast default | Word senses enabled |
| --- | ---: | ---: | ---: |
| Correct / answered | 29 / 34 | 30 / 36 | 34 / 39 |
| Wrong answers | 5 | 6 | 5 |
| Abstentions / correct withholdings | 7 / 1 | 5 / 1 | 2 / 1 |
| Precision | 85.3% | 83.3% | 87.2% |
| Coverage | 81.0% | 85.7% | 92.9% |

Two answers changed between v4 and the fast default. The default correctly attributed “departed” to Una inside a quotation, and returned an incomplete Italian subject for Bulgaria and Romania. The opt-in mode reproduced the enriched revision on all 42 queries. It recovered the three requested sense IDs and classified “hearing” correctly as an ability in the audiology sentence. The other 38 answers agreed between modes.

All 65 tests passed. Through the fast default, `purchase` retained Penske Automotive Group as its subject, Saturn Corporation as its object, and embedded modality. The Italian announcement linked `venerdì` as its time and `selezionata` as its content. Both quoted actions in the Apple story retained Steve Jobs as their speaker. Both modes withheld a literal sale for “Anna vende illusioni.” A mixed-mode HTTP batch preserved ordering and produced the same graphs as individual requests. [Factual regressions](../../tests/test_factual.py) · [CLI and batch checks](../../tests/test_batch.py)

### Warm request latency

Each cell gives the median / p95 over five warm requests on the 8 GiB Apple A18 Pro. The profiled run rotated the order of all three configurations for each input and shared the same loaded model instances. Noun-heavy requests rotated through three English sentences. All batch results matched the corresponding single-document graphs within each mode.

| Workload and batch size | Frozen baseline | Fast default | Word senses enabled |
| --- | ---: | ---: | ---: |
| Noun-heavy, batch 1 | 9.26 / 11.26 s | 9.28 / 10.87 s | 12.62 / 14.53 s |
| Noun-heavy, batch 2 | 21.54 / 28.27 s | 21.02 / 29.70 s | 29.51 / 34.97 s |
| Short question, batch 1 | 31.15 / 31.97 ms | 27.52 / 32.23 ms | 28.13 / 29.48 ms |
| Short question, batch 2 | 29.15 / 49.21 ms | 27.60 / 28.90 ms | 28.34 / 31.94 ms |

The default's noun-heavy medians were 1.003× and 0.976× the frozen baseline for one and two documents. The acceptance ceiling was 1.10×. Both sent identical arguments to NuExtract on every measured request. Per noun-heavy document, each made one or two event-noun calls, and the third sentence also needed one role call. Opt-in added one lexical call per document and used the longer noun prompt. The short question needed zero NuExtract calls in every mode.

In the initial separate-process run, the noun-heavy single-document default missed the ceiling at 14.03 s versus 9.92 s baseline. At batch size two it passed at 21.76 s versus 19.83 s. The interleaved profile attributed 92.9% of the default's measured noun-heavy time to NuExtract calls. The small sample and variation between runs limit how precisely these timings predict production latency. [Per-request profiles, original timings and call counts](fast-default-results.json)

### Reproduce the two current modes

After preparing the frozen source and local assets as described below, run the commands sequentially on the same machine.

```sh
mkdir -p build/fast-default
uv run python evaluation/factual/check.py blind > build/fast-default/fast-answers.jsonl
uv run python evaluation/factual/check.py blind --word-senses > build/fast-default/senses-answers.jsonl
uv run python evaluation/factual/report.py build/fast-default/fast-answers.jsonl build/fast-default/senses-answers.jsonl
PYTHONPATH="$PWD/build/factual/v4/src" uv run python evaluation/patches/timing.py
uv run python evaluation/patches/timing.py
uv run python evaluation/patches/timing.py --word-senses
uv run python evaluation/factual/paired_timing.py build/factual/v4/src
```

## Historical comparison of the frozen revisions

The original evaluation compared v4 against the enriched revision. The source trees, original grader, query labels, and prior regression evidence have recorded SHA-256 digests. [Manifest](manifest.json)

### Blind factual result

**The candidate missed the 98% precision target for unattended answers.** It recovered five additional correct answers across 42 queries in 11 languages. Both revisions correctly withheld attribution once. The candidate abstained on two other queries. [Scores and confidence intervals by language, query family and source](results.json) · [Paired answers](answers.jsonl)

| Blind measure | Frozen baseline | Candidate |
| --- | ---: | ---: |
| Correct / answered | 29 / 34 | 34 / 39 |
| Precision | 85.3% | 87.2% |
| Coverage | 81.0% | 92.9% |
| Wrong answers | 5 | 5 |
| Precision interval, resampling documents | 68.9–100% | 72.5–100% |
| Documents with every returned answer correct | 15 / 18 | 17 / 20 |

On the 12 treebank queries the baseline answered eight correctly and two incorrectly. The candidate answered eight correctly and three incorrectly. It returned an incomplete subject for the Italian sentence about Bulgaria and Romania. On the 30 authored queries, the candidate rose from 21 to 26 correct and from three to two wrong. It recovered an in-quote speaker, distinguished auditory ability from an event, and selected all three queried word senses, including the same evaporation sense in English and Spanish.

Both revisions reversed the participants of a Spanish passive. Two additional Spanish errors were exact-span mismatches in the same sports sentence. The returned object included a meaningful modifier outside the prewritten gold span. The strict score counts both span mismatches. The Danish speaker and the Malay seller remained unanswered. The development score rose from 3/9 to 8/9, with one noun-reading error remaining. Both revisions passed all four calibration queries. In the cumulative development comparison, role and scope changes reached 7/9, adding senses reached 8/9, and adding the noun prompt kept 8/9. Every answer from the original blind run was reproduced after the regression fixes. [Original blind-run manifest](blind-manifest.json) · [Development ablations](ablations.jsonl)

### Regression results

Across the 385 known cases, 336 stayed correct, six became correct, nine regressed, and 34 continued to fail. Complete case scores moved from 345 to 342. Both runs passed all 88 supplied-language shared cases. With automatic routing, both selected 87/88 language labels correctly, while complete graphs fell from 87/88 to 85/88. Three cases lost a complete factual answer under ambiguity, two Danish and one Malay. One Indonesian case recovered. [Per-suite and language totals and changed cases](regression-results.json)

| Regression measure | Baseline | Candidate |
| --- | ---: | ---: |
| Transfer roles on 44 inputs | 55/55, zero extras | 55/55, zero extras |
| News scoped links, 27 sentences | 29/36 | 29/36 |
| News scoped links, 32 previously reserved sentences | 19/30 | 19/30 |
| Agent mismatches on comparable news roles | 5/29 | 3/32 |
| Speaker mismatches on comparable news roles | 1/7 | 0/7 |
| Opposite polarity on comparable news events | 2/66 | 2/66 |
| Noun events, 32 sentences, hits / predicted / annotated | 38 / 73 / 54 | 42 / 81 / 54 |
| Noun events, earlier 10 sentences, hits / predicted / annotated | 13 / 18 / 17 | 8 / 13 / 17 |
| Noun events, 12 controlled contrasts, hits / predicted / annotated | 12 / 12 / 12 | 12 / 12 / 12 |

In the GM article, the baseline assigned Penske as the purchase object. The candidate binds Penske as buyer and Saturn Corporation as goods, with `ili:i32788` and embedded modality. In Italian, `venerdì` now has a `TIME` edge and the selection clause has the `CONTENT` edge. In the Apple article, both “inspired” and “bring” now point back to Steve Jobs through the reporting event.

The regression run also caught an interaction between contextual and lexical classification. A WordNet choice reinstated a literal sale after the transfer reader had withheld it. The final extractor shares the contextual verdict by source occurrence and runs the same contextual check for a newly proposed transfer reading. All three supplied-language graphs that had selected a purchase or sale ILI were replayed after this correction. Every automatic case was rerun after the routing correction. The 44 transfer cases returned to 44/44 correct. [Targeted replay](refresh_transfers.py)

### Serving and routing

On the same 8 GiB Apple A18 Pro, the short explicit-language question required zero model calls in both revisions. Its warm single-document median moved from 37.8 to 30.9 ms. For the three rotating noun-heavy sentences the median moved from 9.26 to 15.76 seconds, with p95 moving from 10.68 to 19.67 seconds. At batch size two the noun-heavy median moved from 19.88 to 31.99 seconds and p95 from 21.82 to 36.43 seconds. Each noun-heavy input added one lexical sense selection. Each timing statistic uses five warm requests. All ordered batch outputs matched their single-document references. The six held-out documents retained 19/19 expected roles, 10/10 scoped projections, and all three identity checks. All 61 tests passed. All 89 registered parsers passed the source-coverage checks. [Serving measurements](serving.json)

The detector thresholds were fitted on 967 UD development inputs in 11 languages and evaluated on 929 test inputs. Confidence cutoffs were 0.90 for 2–5 and 6–12 words and 0.60 for 13–28 words. On test, 130/133 short, 191/192 medium, and 275/278 long detections above the respective cutoffs were correct. The short-input figure is 97.7%. Across lengths the cutoffs accepted 603/929 inputs. The production router can compare the parsing evidence below a cutoff. The development bank includes Norwegian Bokmål as a Danish confusable. It lacks Malay. On the prior routing controls, standalone language choices improved from 20/28 to 21/28 and mixed-language intervals stayed at 6/6. [Calibration code](calibrate.py)

On 94 independent test inputs, both routers selected the labeled language on 90. The candidate consulted an alternate on 31 inputs, up from 12. Among routes the runtime marked decisive, the candidate got 75/76 correct versus 86/88 for the baseline. That higher precision came with fewer decisive routes. These checks grade language selection separately from extraction.

An intermediate regression run exposed Spanish–Portuguese cues also being applied to Italian. The final comparison restricts these cues to their documented language pairs. On 202 ambiguous development texts, the parser comparison selected 145 correct routes versus 139 for the detector leader alone. Adding a detector log-odds weight of 0.5, 1, 2, 4 or 8 produced 142, 143, 139, 139 and 139 correct routes. The final router uses the detector to nominate candidates and the calibrated thresholds to decide when to compare them. This cue correction applies only to automatic routing. All 42 blind factual queries supplied their language. [Development and reserved routing results](routing-results.json)

## Evaluation design

The factual pilot includes development probes, active/passive calibration, and blind questions written before inspecting either revision’s answers. The blind set combines sentences from the UD 2.15 GUM, AnCora, ISDT, and DDT test partitions with authored contrast groups. Translations, voice alternations, participant swaps, and quotation variants stay in the same document family. The previous 385 cases, including the 32 parallel news sentences, belong to regression testing. [Query labels](queries.json) · [GUM](https://github.com/UniversalDependencies/UD_English-GUM/tree/r2.15) · [AnCora](https://github.com/UniversalDependencies/UD_Spanish-AnCora/tree/r2.15) · [ISDT](https://github.com/UniversalDependencies/UD_Italian-ISDT/tree/r2.15) · [DDT](https://github.com/UniversalDependencies/UD_Danish-DDT/tree/r2.15)

Each query requires its full set of annotated answers. An extra answer or an unsupported span fails the query. Explicitly enumerated aliases allow equivalent source spans. Precision divides correct answers by answered queries. Coverage divides answered queries by all queries. The grader records a correct withholding separately. Unanswered cases contribute zero to the number of correct answers used for the release decision. The sense and nominal-reading questions measure lexical meaning separately from commitment. [Grader](check.py)

Confidence intervals for query precision resample whole document families 5,000 times. Resampling a small slice with zero observed errors gives a degenerate interval. The report also gives an exact 95% interval for the proportion of answered document families with every answer correct. These two intervals describe different quantities. The factual pilot is small, and individual language and family estimates are provisional. [Scoring](report.py)

## Reproduce the comparison

Run from the checkout root. The two reverse patches reconstruct the enriched revision (v5) and its baseline (v4) from the fast-default checkout. Both revisions use the same project-local model assets. The corpus preparation command downloads pinned UD 2.15 files into the ignored build directory. Subsequent extraction and scoring run offline.

```sh
uv run text-to-graph-setup --lexicon-only
mkdir -p build/factual/{v5,v4}
cp -R src build/factual/v5/
(cd build/factual/v5 && gzip -dc ../../../evaluation/factual/enriched.patch.gz | patch -s -E -p1)
cp -R build/factual/v5/src build/factual/v4/
(cd build/factual/v4 && gzip -dc ../../../evaluation/factual/baseline.patch.gz | patch -s -E -p1)
export TEXT_TO_GRAPH_MODEL_DIR="$PWD/.cache/text-to-graph"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
uv run python evaluation/factual/corpus.py
uv run python evaluation/factual/calibrate.py dev
uv run python evaluation/factual/calibrate.py test
PYTHONPATH="$PWD/build/factual/v4/src" uv run python evaluation/factual/check.py dev cal blind > build/factual/baseline.jsonl
PYTHONPATH="$PWD/build/factual/v5/src" uv run python evaluation/factual/check.py dev cal blind > build/factual/candidate.jsonl
uv run python evaluation/factual/report.py build/factual/baseline.jsonl build/factual/candidate.jsonl
PYTHONPATH="$PWD/build/factual/v5/src" uv run python evaluation/held_out.py
PYTHONPATH="$PWD/build/factual/v5/src" TEXT_TO_GRAPH_MAX_LOADED_LANGUAGES=1 uv run python evaluation/clauses/check.py coverage
PYTHONPATH="$PWD/build/factual/v5/src" uv run python evaluation/patches/timing.py
uv run python -m unittest discover -s tests
```

The lexical index uses OMW 1.4, OdeNet 1.4 and the versioned Russian WordNet conversion. It indexes English, French, Spanish, German, Italian, Portuguese, Danish, Norwegian Bokmål, Russian, Arabic, Indonesian, and Malay. Synsets need a shared ILI and an English definition to be offered to the model. More than six eligible verb senses, a missing dictionary entry, or an unclear model result leaves the event without a selected sense. Per-lexicon license and citation metadata are preserved in SQLite and the original downloads. [OMW data](https://github.com/omwn/omw-data/releases/tag/v1.4) · [OdeNet](https://github.com/hdaSprachtechnologie/odenet/releases/tag/v1.4) · [Russian WordNet converter](https://github.com/igamasniak/omw-converters/releases/tag/v0.1)

To regenerate the multilingual regression comparison, run the checked-in evaluator on each source tree. The factual scorer writes its report to stdout, which preserves the earlier evaluation artifacts.

```sh
suites=(fresh fresh-auto literal-controls shared auto news transfers contrasts nominal-contrasts blind-nouns stories)
PYTHONPATH="$PWD/build/factual/v4/src" uv run python evaluation/patches/run.py build/factual/regression/before "${suites[@]}"
PYTHONPATH="$PWD/build/factual/v5/src" uv run python evaluation/patches/run.py build/factual/regression/after "${suites[@]}"
uv run python evaluation/factual/regression.py build/factual/regression > build/factual/regression.json
uv run python evaluation/factual/ablate.py build/factual/v4/src
PYTHONPATH="$PWD/build/factual/v4/src" uv run python evaluation/factual/route_test.py
uv run python evaluation/factual/route_test.py
```

The paired answer rows contain split, document, language, trigger, query family, expected answer, baseline result and candidate result, in that order. Each result includes the observed answer strings and the grade.
