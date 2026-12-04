# Text to Graph v1

This directory preserves the earlier multilingual project and its Python 3.12 dependency lock. The [current project](../README.md) uses English AMRBART. To reproduce a v1 evaluation from the repository root with previously staged models, run commands such as `TEXT_TO_GRAPH_MODEL_DIR="$PWD/.cache/text-to-graph" uv run --project legacy --locked python evaluation/held_out.py`. The installation instructions below apply when working inside this directory.

Text to Graph turns a UTF-8 document into a JSON graph of entities, events, and relationships. Verbose output links each edge to the words that support it. For example, a sentence about a sale can answer “Who bought Beacon?” and show where the buyer was named.

## Install once

**Model setup downloads about 19.3 GiB into `.cache/text-to-graph/` at the root of your clone.** Git ignores this directory. Allow additional space for the Python environment, its spaCy packages, and temporary downloads.

1. On an Apple Silicon Mac, install `uv`. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)
2. From the cloned project directory, let `uv` create the Python 3.12 environment and install the locked dependencies.

   ```sh
   uv sync
   ```

3. Run the model installer. If you already have models in `~/.cache/text-to-graph`, stop the server and move that folder to the project's `.cache/text-to-graph/` before this step. If you previously set `TEXT_TO_GRAPH_MODEL_DIR`, unset it to select the project default.

   ```sh
   uv run text-to-graph-setup
   ```

   Setup verifies each file against the inventory, builds the offline WordNet sense index, and finishes with `Ready. 89 language routes staged.` If interrupted, run the same command again to resume.

## Extract your first graph

Open two terminals in the project directory.

**Terminal 1 — start the local server** and leave it running. It listens on `127.0.0.1:8000` and loads the language models into memory on the first request.

```sh
uv run text-to-graph-server
```

The server automatically selects Metal on supported Apple Silicon. To pin a device or warm models before the first request, see [Inference devices](#inference-devices).

**Terminal 2 — submit a sentence.** The CLI prints compact JSON containing `nodes` and `edges`.

```sh
uv run text-to-graph "On Monday, Harbor Robotics sold Beacon to Northstar Labs."
```

Find the edge with `"predicate": "BOUGHT"`. Its `source` and `target` identify **Northstar Labs → BOUGHT → Beacon**. Its `source_event` identifies the sale. Use `--pretty-print` to read the relationships by name.

```sh
uv run text-to-graph --pretty-print "On Monday, Harbor Robotics sold Beacon to Northstar Labs."
```

The buyer's outgoing edge appears as

```text
Northstar Labs (ORGANIZATION)
  └─ BOUGHT → Beacon (entity)
```

Diagrams also mark qualifications such as negation. Use `--verbose` for the full JSON with evidence, mentions, mappings, unresolved items, and model diagnostics. Combine `--verbose --pretty-print` to see the mention and mapping layer in the diagram.

### Process a file, call the API, or use Python

**File.** In a shell such as Bash or Zsh, redirect your UTF-8 document into the CLI and save the JSON output to a file.

```sh
uv run text-to-graph < document.txt > graph.json
```

**HTTP.** Send the same document directly to the running server. The JSON body accepts an optional `language` code and the booleans `verbose` and `pretty_print`. Both default to `false`. Set `"pretty_print": true` for a UTF-8 `text/plain` response.

```sh
curl http://127.0.0.1:8000/v1/graph \
  -H 'Content-Type: application/json' \
  -d '{"text":"On Monday, Harbor Robotics sold Beacon to Northstar Labs.","pretty_print":true}'
```

**Python.** Start the project interpreter with `uv run python`. The library runs inference in the current process with its own model cache. `extract_graph()` returns the full graph, and `graph.to_dict()` includes its evidence and diagnostics.

```python
from text_to_graph import extract_graph

graph = extract_graph("Blue Hour was written by Nia Voss.")
print(graph.edges)
```

## Batch HTTP API

`POST /v1/graph/batch` accepts **1–32 documents** and returns their graphs in one response. Supply a `text` string for each document. Set `language` when you know the detector code, or omit it to detect the language from that document. You can mix languages and set `"word_senses": true` independently on each document.

```sh
curl -sS http://127.0.0.1:8000/v1/graph/batch \
  -H 'Content-Type: application/json' \
  -d '{
    "documents": [
      {"text": "Blue Hour was written by Nia Voss.", "language": "en"},
      {"text": "El museo prestó un telescopio a Lucía.", "pretty_print": true}
    ]
  }'
```

Read `results` in input order. Each entry has a zero-based `index`. Set `verbose` and `pretty_print` per document. In this example, the first `graph` is a compact JSON object and the second is a diagram string. Verbose JSON includes evidence offsets into that document's `text` and a `profile.status` of `"partial"` when a model stage was unavailable.

Check each entry even when the request returns **HTTP 200**. An invalid document or an extraction failure produces an `error` for that index, and the other documents keep their results. For example, sending an unknown language code on the second document produces the following entry in `results`.

```json
{"index": 1, "error": {"code": "invalid_document", "message": "Unknown detector language code"}}
```

A per-document processing failure uses the code `extraction_failed`. If `documents` is missing, is not an array, or falls outside the 1–32 limit, the server returns **HTTP 422** for the whole request. For larger inputs, send groups of up to 32 documents. The service groups passages by language and uses parsed sentences to ground missing event roles.

## Read the graph

Compact JSON contains entities, values, resolved events, and the directed edges between them. Names and objects can appear without a canonical type. Event and edge scope preserve negation, modality, attribution, and conditions. When a scope link points to a hidden node, a boolean qualifier such as `"conditional": true` preserves its meaning.

Use verbose JSON to inspect the underlying extraction records.

| Field | What to look for |
| --- | --- |
| `tokens` | Ordered source occurrences with an evidence ID, part of speech, lemma, and dependency. Expanded contractions can share evidence. |
| `nodes` | Word and phrase mentions, entities, values, and events with document-local IDs. A recognized concept or event has a `canonical_id`, such as `SALE`. |
| `edges` | Directed relationships between nodes. Event roles identify participants such as the buyer. Derived relationships such as `BOUGHT` point to their source event. |
| `evidence` | Quoted source text with character offsets. In Python, `text[start:end]` reproduces the quote. |
| `unresolved` | Ambiguous references, unfamiliar predicates, and suggestions awaiting confirmation. |
| `profile` | Detected language, parser routes, model versions, and completion status. Inspect the routes when the status is `partial`. |
| `revision` | SHA-256 digest of the original UTF-8 input. |

Follow `HAS_PART` from a phrase to its content words and `MENTION_OF` from a mention to a semantic node. Each mention lists its constituent token IDs. Unmapped words remain searchable. For “Who lent the camera to Inez?”, the loan has questioned scope and the `open_role` in `unresolved` points from its `LENDER` slot to “Who”. `CONTENT` links a report, denial, or question to the event it concerns.

Check `scope` when interpreting an event or a derived edge. For example, “offered to sell” can produce a sale with prospective modality. Scope also records negation, attribution, and conditions.

## Project map

| Part | Responsibility |
| --- | --- |
| [Project configuration](pyproject.toml) · [Python version](.python-version) · [Dependency lock](uv.lock) | Define the package and its three commands, select Python 3.12, and pin the dependency versions that `uv` installs. |
| [CLI and Python entry points](src/text_to_graph/__init__.py) · [HTTP server](src/text_to_graph/server.py) | Expose `extract_graph` to Python and let the CLI submit documents to a persistent local server. |
| [Installer](src/text_to_graph/setup.py) · [Catalog loader](src/text_to_graph/catalog.py) · [Model inventory](src/text_to_graph/catalog.json) | Map languages to parsers and locate, download, and verify the files used during inference. |
| [Extraction pipeline](src/text_to_graph/pipeline.py) · [Model loading](src/text_to_graph/models.py) · [Language cache](src/text_to_graph/cache.py) | Detect the language and route passages to a parser. NuExtract3 fills missing participant roles on Apple Silicon, FastCoref resolves English references, and the cache reuses models across requests. |
| [Parser adapters](src/text_to_graph/native.py) | Adapt language-specific parsers to common token and sentence records. The package includes readers for [Amharic](src/text_to_graph/amharic.py), [Egyptian Arabic](src/text_to_graph/egyptian.py), and [Malay](src/text_to_graph/malay.py), plus small [Amharic feature tables](src/text_to_graph/amharic_features.json.gz) and [Stanza resource metadata](src/text_to_graph/stanza_resources.json). |
| [Semantics](src/text_to_graph/semantics.py) · [Vocabulary](src/text_to_graph/vocabulary.py) · [Graph records](src/text_to_graph/graph.py) | Assign event roles and scope, map them to shared predicates, and assemble nodes and edges with source evidence. |
| [Tests](tests/) · [Evaluation scripts and samples](evaluation/) | Check extraction and service behavior, compare predictions with hand-labeled readings, and exercise each parser on native text. |
| [Design proposal](docs/proj-proposal.md) | Explains the design rationale and the intended readings of the seven [example paragraphs](evaluation/example_paragraphs.txt). |

## Language coverage and server options

The detector recognizes **176 language codes** and **89** have a local parser. All 89 have source-token coverage checks. The sentence evaluations cover questions, reported events, loans, sales, gifts, and event nouns in Arabic, Danish, English, French, German, Indonesian, Italian, Malay, Portuguese, Russian, and Spanish. Accuracy varies by language and construction. [Multilingual evaluation results](evaluation/clauses/README.md)

| Task | Command |
| --- | --- |
| List parsers and tested constructions by language | `uv run text-to-graph-setup --list` |
| Set the input language explicitly | `uv run text-to-graph --language id "Ani meminjamkan buku kepada Budi."` |
| Inspect server health and loaded languages | `curl http://127.0.0.1:8000/health` |
| Preload languages on the running server | `uv run text-to-graph --preload ar id` |
| Start with English preloaded and room for eight languages | `uv run text-to-graph-server --preload en --max-loaded-languages 8` |

The server keeps up to four languages in memory by default and evicts the least recently used idle language when the cache fills. English and its coreference model share a slot, as do both Chinese script variants. Set the default with `TEXT_TO_GRAPH_MAX_LOADED_LANGUAGES` or override it with the server flag. To use a different port, pass the same `--port` value to the server and CLI. HTTP clients can preload languages by posting `{"languages":["ar","id"]}` to `/v1/languages/preload`.

### Grounded predicates and local enrichment

Use `text-to-graph --grounded "Nora followed the river."` or send `"grounded": true` on a single or batch document to include open predicates, participant roles and their original character spans. Python exposes the same view through `from text_to_graph.output import present` and `present(extract_graph(text), grounded=True)`. An unresolved role may retain source wording while its referent is unknown. A directive can describe intended participants. Its prospective scope carries through to derived relationships.

Graphiti is an optional experiment. Install its dependencies with `uv sync --extra graphiti` and stage the local E5 embedding weights with `uv run --extra graphiti text-to-graph-setup --graphiti`. Configure an existing loopback generator with `TEXT_TO_GRAPH_GRAPHITI_URL=http://127.0.0.1:PORT/v1`. For a server exposing multiple models set `TEXT_TO_GRAPH_GRAPHITI_MODEL` to its model ID. Request enrichment with `--graphiti`, `graphiti=True` in Python or `"graphiti": true` per HTTP document. Each request uses an in-memory Relate database. If the generator is unavailable, the native graph reports the reason in its enrichment status.

By default, the extractor uses a compact grammatical prompt for event nouns and reports `lexical_senses` as skipped with zero calls. To request WordNet interlingual sense identifiers such as `ili:i21792`, pass `word_senses=True` to `extract_graph`, send `"word_senses": true` in an HTTP document, or run `text-to-graph --word-senses --verbose "The water evaporated."`. Verbose output includes sense IDs even for events whose frame is unresolved. Word-sense extraction enables dictionary context in the noun prompt, contextual sense selection for eligible predicates, and domain roles supported by a verified WordNet reading. For an existing installation, `uv run text-to-graph-setup --lexicon-only` stages the dictionaries and builds their local SQLite index. Source attribution and license metadata are in the index’s `sources` table.

Quoted actions can carry `scope.reported_by` and `scope.attributed_to`. Control clauses retain the embedded verb’s own object and modality. A tentative automatic route can retain roles shared by two interpretations and record disputed answers in `unresolved`. The graph’s `profile.routes` records the detector threshold and the routing decision. [Factual evaluation](evaluation/factual/README.md)

The graph represents organization membership with `MEMBER`, `ORGANIZATION`, and `POSITION`. A figurative purchase can produce a `BELIEVE` event with `BELIEVER`, `CONTENT`, and source polarity. To query an announcement about a refusal, follow its `CONTENT` edge to `REFUSE`, then follow `ACTIVITY` to the embedded action. Ambiguous automatic routes can record an alternate parser and the decision under `profile.routes`. [Paired evaluation](evaluation/patches/README.md)

## Inference devices

The service requires an Apple Silicon Mac with MLX Metal and PyTorch MPS. Both `auto` and `metal` select the Apple GPU. Language parsers run on CPU and English coreference runs on MPS.

NuExtract3 uses the publisher’s 4-bit MLX weights. It classifies ambiguous nominal occurrences in groups of up to eight and checks ambiguous loan, sale, and gift readings. Each request finishes all eligible batches. The per-route stages `nominal_events` and `transfer_sense` report their call counts and status. The parser binds roles first. For recognized events with missing roles, NuExtract proposes source phrases. The graph accepts a filler when the phrase identifies one occurrence with the appropriate grammatical role. Each route reports model calls and accepted roles under `profile.routes[].stages.nuextract`. The status is `skipped`, `complete`, or `unavailable`.

To load the reader and English coreference before serving requests, run:

```sh
uv run text-to-graph-server --backend metal --preload en --warmup
```

`GET /health` reports device placement. The CLI, Python library and both HTTP endpoints use the same extraction pipeline. See the [multilingual reader comparison](evaluation/nuextract/README.md) for paired quality and latency measurements.

## Tests and evaluation

Run these from the project directory after installation.

| Command | What it checks |
| --- | --- |
| `uv run python -m unittest discover -s tests` | Graph extraction, evidence offsets, CLI and API behavior, model setup, and cache eviction. |
| `uv run python evaluation/held_out.py` | Roles, relationships, and scope for six hand-labeled English, French, and Spanish documents. |
| `uv run python evaluation/languages.py ar id` | Parser annotations and offsets, with batch parity checks on routes with batched parsers. Omit the codes to check all 89 parser routes. |
