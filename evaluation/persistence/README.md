# Persistent graph evaluation

The Homebrew comparison measures standalone AMRBART and the production pipeline on identical input, traces six returning references to source passages, and tests the optional reranker. It includes a one-command runner and the full measurements. [Homebrew scorecard](homebrew-comparison.md)

## Revisable pronoun identities

The three-arm evaluation scores pending candidates, clarifications, conflicts and corrections after each incoming sentence, with a separate literary corpus and long-stream benchmark. [Results, limitations and reproduction](revision-report.md)

## Short-passage F-Coref pruning

“Nora borrowed a book. She returned it.” used 11 model tokens. F-Coref allocated two mention slots and retained “She” and “it,” leaving each pronoun without an antecedent. A minimum of four slots also retained “Nora” and “a book.” Both pronouns then linked to their original Neo4j entities through F-Coref, in a single two-sentence submission and in two consecutive submissions. All six references in the original local fixture resolved, and the three ungrounded controls acquired zero identities.

Before testing the minimum, we froze 24 additional passages with 29 labeled targets. The 12 clear passages have 16 target pronouns. Each method received the same native AMRs, BGE encoder, source boundaries and writer. Eight passages leave a pronoun ambiguous. Four supply no antecedent for their five target pronouns. Any definite choice on those 13 targets counts as an error. [Frozen passages and gold antecedents](short-pronouns.json)

| Resolver | Clear targets linked correctly / 16 | Wrong links on clear targets | Unsupported choices / 8 ambiguous | Unsupported choices / 5 ungrounded |
|---|---:|---:|---:|---:|
| Stock F-Coref | 4 | 1 | 6 | 0 |
| F-Coref with a four-mention minimum | 12 | 1 | 7 | 0 |
| LingMess | 14 | 0 | 7 | 0 |

Stock F-Coref was the production policy for this comparison. The four-mention minimum preserved all four correct baseline links, but it chose the bowl in “A cup hit a bowl. It cracked,” which the baseline deferred. It also switched an existing unsupported choice from Ivy to Lena in “Lena called Ivy. She laughed.” LingMess made a definite choice on the cup-and-bowl passage as well. On the separate example “Nora met Ava. She smiled,” both F-Coref variants picked Ava and LingMess picked Nora. Each trial failed the requirement of zero new incorrect links. [Decisions, source evidence and timings](short-pronoun-results.json) · [LingMess checkpoint](https://huggingface.co/biu-nlp/lingmess-coref/tree/fa5d8a827a09388d03adbe9e800c7d8c509c3935)

Median warmed time per segment on this CPU was 70 ms for stock F-Coref, 78 ms with the minimum and 1.29 s for LingMess. The corresponding 95th percentiles were 123 ms, 114 ms and 1.78 s. Each F-Coref variant processed 96 timed segments over two passes. LingMess processed 48 in one pass.

To repeat the comparison on the configured Homebrew service, run the commands below in order. The first saves the AMRs once. The second verifies the parse fingerprint and the pinned LingMess weights. Timings cover warmed inference, retrieval and durable writes. Parsing and diagnostic reads occur outside the timer.

```sh
.venv/bin/python evaluation/persistence/pruning.py --parses build/short-pruning-amrs.json --output build/short-pruning.json
.venv/bin/python evaluation/persistence/pruning.py --parses build/short-pruning-amrs.json --lingmess-against build/short-pruning.json --output build/lingmess-pruning.json
```

## Earlier isolated-server run

The F-Coref and BGE baseline is the default. On four held-out homonym streams, adding GLiNER increased correct links from six to eight out of twelve resolvable references. It also assigned the caver Quinn Rose to the baker's identity. Its accepted-link precision was 8/9, below the proposed 99% adoption threshold. Six correct baseline links are too few to establish 99% production precision. [Recorded decisions, timings, and per-stream scores](results.json)

## Identity resolution

Each stream introduces two people sharing a display name with distinct trusted identifiers. Each probe arrives as a fresh document in the same collection. Its inputs include only previously accepted descriptions. The four held-out streams contain twelve resolvable references and four deliberately ambiguous mentions. The independent replays start with an empty collection for each arm. Frozen participant graphs isolate the resolver from parser errors. The examples and gold labels were authored for this project. [Streams and gold decisions](streams.json)

| Independent replay | Correct links | Wrong links | Deferred | Correct links / resolvable |
|---|---:|---:|---:|---:|
| Identifier, alias, and lexical rules | 0 | 0 | 16 | 0/12 |
| Rules and F-Coref | 0 | 0 | 16 | 0/12 |
| Rules, F-Coref, and BGE | 6 | 0 | 10 | 6/12 |
| Add GLiNER on ambiguous shortlists | 8 | 1 | 7 | 8/12 |

A second run reproduced the per-arm counts and the fresh-text alignment and linking scores. Every resolvable identity reached the top 20 in every arm. All trusted introductions stayed distinct. In the separate comparison holding the baseline candidate lists and profiles fixed, GLiNER accepted ten links and got eight right. The independent replay changes what later profiles contain. The coverage gain there was 16.7 percentage points, with a percentile bootstrap interval of 0 to 33.3 points when resampling the four held-out streams. This small challenge is informative about homonyms and deferral.

The reranker score floor of 0.8 and top-two margin of 0.3 came from two separate development streams. Identical descriptions retain distinct candidate IDs and receive equal scores. The worker took about seven seconds to return its first result and a median 26 ms for the remaining uncached scoring requests. Production ingestion uses the baseline.

## Persistence, local language, and scale

- All 25 tests passed with database integration enabled. A separate graceful server restart preserved a previously committed delta and its complete decision history. Replaying the passage after restart returned the original receipt. The database integration suite reads back all 121 archived English AMRs and compares the complete segment, including root, ordered nodes, edges, literal attributes, parser status, source text, and offsets. It also covers transaction rollback, retries following a partial passage, simultaneous callers, conflicting content, missing parses, collection boundaries, and later evidence for a deferred mention.
- Eight fresh sentences exercised the real parser and both encoders. All 12 labeled referential spans aligned to the expected AMR roles. Five of six returning references linked correctly. “She returned it” left Nora unresolved and recovered the book. None of the three ungrounded or nonreferential probes acquired an identity. These figures grade the listed mentions. [Fresh inputs and annotations](local.json)
- A separate chronological run ingested **10,000 distinct vessel registrations**. A read-only probe after 1, 100, and 10,000 intervening segments retrieved the originally registered vessel first, linked it by description, and verified its original passage each time. Every registration used the production Neo4j writer. Frozen AMRs and precomputed BGE profiles isolate database ingestion cost. Each probe used the live encoder. The probes did not teach later probes the answer.
- On the 8 GiB Mac, cached ingestion averaged **40.5 segments/s** with **38 ms p95**. A separate warmed run ingested **32 distinct archived English sentences in 96.8 s** through the normal parser and resolver, **0.33 segments/s** with **4.52 s p95**. All 32 returned an ordinary parser result. The eight short annotated sentences averaged **0.52 segments/s** including the first parser load. Fresh p95 was **6.89 s** and the median after the first sentence was **0.99 s**. Peak sampled RSS summed over the evaluation client, test Neo4j process, and optional reranker was **3.19 GiB**. System-wide swap usage rose from 3,208 to 4,238 MiB during the comparison. RSS can count shared pages more than once and system swap includes unrelated processes.

## Reproduce locally

The verified run used an isolated, authenticated instance of the installed Homebrew Neo4j Community 2026.09.0 binary. The runners use the project's configured Neo4j connection and create unique collections prefixed with `eval-`. They retain those collections for inspection. The scale command writes 10,000 segments at its default setting.

```sh
uv sync --locked
uv run text-to-graph-setup --identity --reranker
TTG_TEST_NEO4J=1 uv run python -m unittest discover -s tests -v
uv venv --python 3.11 build/identity-reranker
uv pip install --python build/identity-reranker/bin/python 'gliner==0.2.27' 'transformers==5.25.1' 'torch==2.15.0'
uv run python evaluation/persistence/compare.py --reranker-python build/identity-reranker/bin/python --output build/identity-eval.json
uv run python evaluation/persistence/scale.py
uv run python evaluation/persistence/scale.py --fresh 32
```

The comparison reports sampled process memory and swap on macOS. For a shorter database smoke test, use `scale.py --gaps 1 100`. The production CLI, API, Python entry point, and Neo4j connection settings are documented in the [project README](../../README.md).


## Span-grounded resolver evaluation

The v4 experiments use the normal incremental writer and the public delta reader. Configure a disposable Neo4j instance in the environment before running them. Each replay uses new collections. Install the project’s `grounding` extra and identity checkpoints first.

Build the document manifest once. It contains exact Unicode offsets, source identifiers, gold coreference chains, SHA-256 input digests for GUM, and the source-balanced precision protocol. The sampler excludes the twelve previously inspected LitBank books. It chooses two adjacent sentences containing a recurring annotated entity and deduplicates GUM source URLs. The technical stratum includes academic, instructional and textbook prose. Scores apply to these sampled windows.

```sh
out=build/grounding-replay
mkdir -p "$out"
python evaluation/persistence/grounding_corpus.py \
  --litbank build/revisable/litbank/coref/brat \
  --gum build/factual/en_gum-ud-dev.conllu build/factual/en_gum-ud-test.conllu build/specialists/train.conllu \
  --output "$out/manifest.json"
python evaluation/persistence/grounding_regression.py --cache build/revisable --extended --output "$out/regression.json"
python evaluation/persistence/grounding_dev.py parse --manifest "$out/manifest.json" --cache "$out/dev-parses.json"
python evaluation/persistence/grounding_dev.py evaluate --manifest "$out/manifest.json" --cache "$out/dev-parses.json" --output "$out/dev.json"
python evaluation/persistence/grounding_scorecard.py --manifest "$out/manifest.json" --regression "$out/regression.json" \
  --dev "$out/dev.json" --output "$out/dev-gates.json"
```

Run the same parser and evaluator with `--split locked` and separate output paths after the development gates pass. Supply the resulting file to the scorecard with `--locked`. Both versions share the same frozen AMRs. Mention scoring counts every returned span. Accepted-link scoring counts each primary decision to link, requires the exact target offset and an earlier grounded mention from its gold chain, and counts an ungraded surface as an error. Cluster-level and role diagnostics are separate from these scores. The source-balanced check requires one prespecified accepted decision per independent source and uses the four alpha-spending looks in the manifest.

Development diagnostics are provided by `grounding_oracle.py` (gold offsets), `grounding_booknlp.py` (BookNLP-small entity proposals), and `grounding_leamr.py` (pretrained alignment on controlled unary clauses). The model comparators use separate author checkouts on `PYTHONPATH`. The BookNLP run checks each token against its original source slice. The LEAMR run uses spaCy features and singleton token spans on the controlled sentences. Neither comparator changes the configured writer. LitBank's literary data were also used in BookNLP training. [LitBank](https://github.com/dbamman/litbank) · [GUM](https://gucorpling.org/gum/) · [BookNLP](https://github.com/booknlp/booknlp) · [LEAMR](https://github.com/ablodge/leamr)

For the certification tier, freeze a new manifest with `splits.precision` containing the same document records, before examining its outputs. `grounding_precision_cohort.py` checks disjoint source IDs, runs the same parser and writer, selects one accepted link per accepting source by a fixed hash of its position, balances the four genres, and records pooled precision and the lower bounds. Pass its score output to `grounding_scorecard.py --precision`. Sources with zero accepted links do not enter the precision denominator.

## Semantic identity evaluation

Use an isolated local Neo4j service and the installed grounding models. Freeze source manifests before reading system output. The evaluator runs the normal writer with the same AMRs and source prefixes for each arm. Each arm gets its own collection. The phrase arm selects a quotation on the v4 identity anchor. The verifier arm checks the identity with the original quotation. Arm 5 enables both. The development-only oracle adds previously grounded gold candidates to the shortlist. The resolver proposes an identity and the verifier checks that proposal.

```sh
.venv/bin/python evaluation/persistence/grounding_dev.py evaluate --split dev --manifest MANIFEST --cache PARSES --output REPLAY --arms 4 phrase verifier 5 oracle
.venv/bin/python evaluation/persistence/semantic_review.py --manifest MANIFEST --input dev REPLAY --arm 5 --out REVIEW
.venv/bin/python evaluation/persistence/semantic_scorecard.py --manifest MANIFEST --split dev --replay REPLAY --arm 5 --review-a A.json --review-b B.json --output SCORE
```

Give each reviewer only the blind items. An item contains the source prefix, target offsets, earlier mentions assigned to the proposed identity, and other earlier mentions. Reviewers label the complete cluster as `same`, `different`, or `insufficient` and give a rationale. A harmless article or possessive boundary can support the same identity. Return a JSON object keyed by item ID with a `verdict` and `rationale`. Supply disagreements resolved by a third review with `--adjudicated`. Both different and insufficient count as unsuccessful automatic links.

Use `semantic_holdout.py` for a fresh paired manifest. For certification, supply a separately frozen manifest with a `precision` split, the existing release protocol, and enough independent works in each genre. Pass every prior source manifest to `semantic_scorecard.py --prior`. The scorer checks all pooled acceptances and evaluates a predetermined link per accepting source at the scheduled looks. Keep development model reviews and independent release labels identified in the run report.

`semantic_stream.py prepare|parse|evaluate --manifest MANIFEST --out DIRECTORY` uses complete GUM sources in sentence order. The default development pair is the shortest pair sharing an annotated Wikipedia identity. `--all-sources` at preparation selects every GUM source in the original locked split. Corpus annotations are reserved for scoring. Each version receives an independent mixed-source collection. The profile-only arm keeps the original link proposed by the resolver while withholding unsupported alias and profile updates. The same graph then receives the homonym probes. Use `semantic_propagation.py` on the three replay files to score cluster conflicts and fragmentation at initial and final decisions.

To freeze an independent semantic certification cohort from raw text, supply a JSONL file with one complete work per line. Each record needs a stable `doc`, work-level `source`, `genre` (`literary`, `dialogue`, `factual`, or `technical`), and `text`. For example, run `.venv/bin/python evaluation/persistence/semantic_holdout.py --prior ORIGINAL_MANIFEST FRESH_MANIFEST --precision-sources SOURCES.jsonl --out PRECISION_MANIFEST`. Use the resulting manifest for the `parse` and `evaluate` steps with `--split precision --arms 5`, create the blind packet, then score both independent reviews. The scorer reports the number of decisions with corpus span labels separately from semantic judgments. Repeated works, empty sources, duplicate certification text and overlapping source identifiers fail cohort preparation.

A precision result from `grounding_dev.py` describes links in separate source collections. The writer used for a continuously growing graph also needs a mixed-source replay with profile updates enabled. For a blind audit of a shared collection, use `semantic_stream_review.py --cohort COHORT --arm v4 V4_REPLAY --arm v5 V5_REPLAY --out PACKETS`. The packet retains source boundaries and earlier members of the actual proposed entity. Keep the arm index private from the reviewers.

The evaluation-only name-boundary trial runs against the same cached parses and live writer in an isolated process. Run `semantic_name_trial.py shared --folder STREAM_DIRECTORY --output TRIAL.json` for a complete stream or `semantic_name_trial.py paired --folder PARSE_CACHE --manifest MANIFEST --split SPLIT --output TRIAL.json` for windows. It checks both ends of a proposed link for partial names, distinguishes complete geographic references and compares lemmatized context across namesakes. The trial requires a new independent review whenever the source evidence differs.

### Alternative readings on a growing graph

The whole-document runner accepts four comparable arms. `4` and `5` run the baseline writers. `local` uses the alternative readings within each source and retains baseline cross-source verification. `alternatives` also verifies alternative readings across sources. Each arm interleaves the same complete documents into a new collection. AMRBART parses are shared across arms, and the writer receives the original sentence text.

```sh
.venv/bin/python evaluation/persistence/semantic_stream.py evaluate \
  --manifest build/v5-alternatives/eligible.json --out build/v5-alternatives/pair-1 \
  --arms 4 5 local alternatives
```

The blinded packet builder takes each arm's observations and includes the earlier members of the proposed entity as of the target commit. Human or model judgments cover the exact primary span and every earlier member. Score each new cross-source identity once per source pair and report dates and scoped identifiers separately. The registered six-source comparisons, intervention commands, frozen hashes and per-work scorecards are in the [local experiment record](../../logs/runs/20261203-v5-alternatives/reports/implementation-and-evaluation.md).
