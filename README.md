# Text to Graph

Text to Graph takes English prose, sends each intact sentence through AMRBART, and returns the model’s native concepts, relationships and values. The CLI, HTTP API and Python library use the same extractor. Inference runs locally on an Apple Silicon Mac. [AMRBART checkpoint](https://huggingface.co/xfbai/AMRBART-large-finetuned-AMR3.0-AMRParsing-v2) · [Authors’ decoder](https://github.com/goodbai-nlp/AMRBART/tree/37e5742411e74d4269c33e8f2c5f5a8a0ed51241)

## Run locally

Install uv, then run the following from the project root. Setup verifies the six checkpoint files and downloads about 1.53 GiB on a fresh installation. Subsequent extraction works offline. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv sync --locked
uv run text-to-graph-setup
uv run text-to-graph "You never get tired of watching them."
uv run text-to-graph --penman "We only discuss aspects of the contact situation."
uv run text-to-graph < document.txt > graph.json
```

On a checkout with the previous specialist trial, `uv run text-to-graph-setup --from-dir build/specialists/amr-model` installs the same verified checkpoint offline. The default cache is `.cache/text-to-graph/amrbart`. Set `TEXT_TO_GRAPH_MODEL_DIR` before setup and extraction to choose a different cache root.

## Read the result

The JSON document contains ordered `segments`. Each segment has source offsets, a decoder status, and a graph with a root, concept nodes, labeled edges and literal attributes. Within a document, `s1.z0` identifies a node in the first segment and `s2.z0` identifies a different node in the second. A repeated target ID inside one graph represents the same participant. AMR argument labels take their meaning from the predicate they belong to.

For “You never get tired of watching them,” the root is `tire-03`. Its `:ARG1` points to `watch-01`, and both predicates have an `:ARG0` pointing to the same `you` node. The root carries `:polarity -` and a `:time` edge to `ever`. The object of watching is `they`. PENMAN renders these same relationships as a readable graph.

The `source` field stores the exact UTF-8 document once, compressed with zlib and encoded in base64. Segment offsets count Unicode code points, starting at zero and excluding the end. They identify the entire input to that parse. Attribute values preserve PENMAN spelling, including quotation marks for strings. `penman.constant.evaluate(attribute.value)` decodes a literal for use in Python.

```python
from text_to_graph import extract_graph

doc = extract_graph("You never get tired of watching them.")
sentence = doc.segments[0]
print(doc.source.text()[sentence.start:sentence.end])
print(sentence.graph.edges)
print(doc.to_penman())
```

A document marked `complete` has an ordinary decoder result for every segment. Check `partial` documents for a repaired graph or for a segment with a missing graph and an explanation. The input and output limits are each 1,024 model tokens, including model delimiters. Overlong sentences retain their full evidence span. An empty or whitespace-only document has status `empty`.

## Serve repeated requests

The standalone CLI loads the model for each invocation. The Python library and local API reuse it within a process. Start the API once to submit successive documents.

```sh
uv run text-to-graph-server --preload
```

In another terminal, either use `uv run text-to-graph --port 8000 --penman "The glaze cracked when the kiln cooled."` or call HTTP directly.

```sh
curl -sS http://127.0.0.1:8000/v2/graph \
  -H 'Content-Type: application/json' \
  -d '{"text":"The glaze cracked when the kiln cooled."}'
```

`POST /v2/graph` treats `text` as English prose. It accepts the optional declarations `language: "en"` and `format: "prose"`. Use `?output=penman` for a graph-only reading. `POST /v2/graph/batch` accepts `{"documents":[{"text":"..."}, ...]}` with 1–32 items. Each result carries its input index and either a document graph or an error. `GET /health` reports the checkpoint revision, installation status and selected device.

CPU is the default on Apple Silicon and the device used for the scored parser comparison. Set `TEXT_TO_GRAPH_DEVICE=mps` before starting the CLI or Python process to use the Apple GPU, or start the server with `--device mps`.

## Build a persistent graph

Run `uv sync --locked` and `uv run text-to-graph-setup --identity` to install the pinned F-Coref and BGE checkpoints. The ingest client connects to Neo4j at `bolt://127.0.0.1:7687` and uses the `neo4j` database by default. Set `NEO4J_USERNAME` and `NEO4J_PASSWORD` in the environment or in the ignored `.env` in the working directory. `NEO4J_URI` and `NEO4J_DATABASE` override the connection defaults. First ingestion creates the TTG constraints and search indexes. The filtered vector index requires Neo4j 2026.01 or newer with Cypher 25. Verification used Homebrew Community 2026.09.0.

```sh
uv run text-to-graph-server --port 8000
```

In a second terminal, append two passages to the same source. Using the running service reuses the loaded models.

```sh
uv run text-to-graph --ingest --port 8000 --source-id office --sequence 0 'Mira filed a report.'
uv run text-to-graph --ingest --port 8000 --source-id office --sequence 1 'She amended it.'
```

`POST /v2/ingest` accepts `text`, `source_id`, `sequence` (default zero), and `collection` (default `default`). Supply complete passages in order and include any whitespace belonging to the original source. Retry an interrupted submission with the identical text and sequence. Each parsed sentence commits individually. The receipt gives its `delta_ids` in order. A conflicting submission returns HTTP 409 with the next expected sequence. A passage containing only whitespace advances the source position and produces an empty receipt.

Read a receipt's segment with `GET /v2/deltas/{delta_id}`. Python callers can import `ingest` and `get_delta` from `text_to_graph`. Segment offsets and mention `source_start` / `source_end` count Unicode code points across the concatenated source. Mention `start` / `end` index the returned segment text. Each new delta has a monotonically increasing `collection_order`. The original AMR, parser status, and decision history remain available when a later passage resolves an earlier mention.

Identities can recur across all documents in a collection. Pass `--collection` for independent material. An explicit identifier immediately following a grounded name, such as `Mira [staff:E7]`, identifies the namespace and local ID. The resolver also recognizes scoped possessive asset tags, such as `North Mill’s feed pump P-17`, when the parser grounds the asset. Global retrieval uses aliases, full-text and vector search, and graph neighbors. F-Coref uses the current segment and up to six recent segments from the same source. It can revisit deferred mentions in that window when an anchored reference provides new evidence. Repeated spellings with ambiguous AMR alignments remain in the native graph and source text. Each accepted mention links to a canonical entity. Event occurrences retain their individual AMR nodes.

A document containing only `John` can bring previously seen Johns into search results. If the writer finds a namesake, it keeps that mention unresolved, even when only one John is known. Linking a one-word name requires evidence beyond a reranker score or shared words such as “after” and “for.” A scoped observation such as `John [staff:J2]` can link to the earlier `staff:J2` record. The [cross-document evaluation](logs/runs/20261203_162242-longitudinal-retrieval/reports/index.md) measures candidate retrieval and committed links separately.

To find the original evidence for a canonical entity in Neo4j Browser, set `$entity_id` to the ID in a link or create decision and run the following query.

```cypher
MATCH (e:TTGEntity {id: $entity_id})<-[:TTG_REFERS_TO]-(m:TTGMention)
MATCH (d:TTGDelta)-[:TTG_MENTION]->(m)
MATCH (s:TTGSource)-[:TTG_PASSAGE]->(p:TTGPassage)-[:TTG_DELTA]->(d)
RETURN s.name AS source, d.sequence AS sequence, m.surface AS mention,
       substring(p.text, d.start - p.base, d.end - d.start) AS passage
ORDER BY source, sequence, d.ordinal, m.start
```

Stock F-Coref (version 1) is the default. Set `TTG_RESOLVER_VERSION=3` on the writer to enable revisable third-person references. For “A cup hit a bowl. It cracked,” the original crack event points to the pronoun occurrence. Its mention exposes a `resolution` with `state`, the active `entity`, candidate IDs, candidate aliases and supporting mention IDs. A pending reference can have zero, one or several candidates. Only a resolved reference has a `TTG_REFERS_TO` edge. Candidate edges run through `TTG_OPTION` and `TTG_CANDIDATE_ENTITY`.

Later segments of the same source can clarify a reference outside F-Coref’s context window. When the writer recognizes competing explicit claims it marks the reference `disputed`. A recognized correction selects the new identity. Read the original delta again for the current state. Its `decisions` list preserves the revisions, their collection order and the evidence offsets. Previously ingested deltas retain their recorded resolver version. The evaluation documents cases where the writer missed a claim and left an incorrect link active. [Revision evaluation](evaluation/persistence/revision-report.md)

The persistence evaluation includes the archived AMR round trip, chronological identity tests, the long-stream retrieval test, and the experimental GLiNER comparison. [Results and reproduction](evaluation/persistence/README.md)


### Source-paired identity verification (v5, experimental)

Start a local writer with `TTG_RESOLVER_VERSION=5 uv run --extra grounding text-to-graph-server` after installing the AMRBART, identity and grounding models. Version 5 keeps the historical mention anchor and adds an optional `quotation` pair of absolute Unicode offsets. Alternative phrases share the same decision.

For an initial proposed link, read `mentions[].decisions[0].verification` using `GET /v2/deltas/{id}`. A supported decision records the proposed entity, the method, and a witness with its earlier delta ID, mention ID and absolute offsets. Fetch the witness delta and subtract its segment start to highlight the passage. When the model scored an antecedent pair, the audit includes its raw logit, its margin over the strongest scored alternative or the null choice, and how each span aligned. These values are model scores. An insufficient verdict leaves a pending mention and keeps its proposed entity available in the audit. Explicit later clarifications use the existing revision and as-of read interface.

The release evaluation measures independently reviewed identity support, correct links per source, and exact quotation accuracy. The source-balanced certification protocol starts at 400 accepting sources. [Evaluation commands](evaluation/persistence/README.md#semantic-identity-evaluation)

To try the alternative identity policy, set both environment variables when starting the writer.

```sh
TTG_RESOLVER_VERSION=5 TTG_V5_POLICY=alternatives uv run --extra grounding text-to-graph-server
```

This policy checks which earlier entity the text identifies through a full or shortened name, an explicit description, or a calendar expression. A country can link across sources when each independently names and identifies it as a country. An AMR `:wiki` label can retrieve a candidate. A new link based on an ordinary cross-source name requires additional evidence in the prose. Competing supported readings leave the mention pending.

Each v5 delta exposes its `resolver_policy`. For a link supported by an alternative reading, the verification record includes the target and witness offsets, the two readings and the reason for the match. The passage records its policy before its first segment, so an interrupted retry uses the original policy. Setting only `TTG_RESOLVER_VERSION=5` selects the baseline verifier.

### Span-grounded resolver (v4, opt-in)

Install the pinned English tagger with `uv sync --locked --extra grounding`, then start the writer with `TTG_RESOLVER_VERSION=4 uv run --extra grounding text-to-graph-server`. Install the existing AMRBART and identity checkpoints as described above. Version 1 is the default. Selecting version 4 applies to newly committed deltas. Replaying an existing receipt returns its original IDs and evidence.

Each v4 mention ID is derived from the delta ID and its two Unicode character offsets. Pronouns, noun heads, full phrases, names and F-Coref proposals can survive a missing AMR. A full phrase can share its identity decision with its head through `primary_id`. The response gives the source detector in `proposals` and the attachment evidence in `alignments`. An empty alignment and a null `node` mean the writer observed a span without a supported AMR node. Each aligned edge includes its ordinal in the returned native graph. A decision can be pending, resolved, disputed or nonreferential. Focused assertions appear in the delta’s `claims` with the participant span, source, observed polarity and modality, and available tense, time or attributed speaker. Qualified observations remain available for inspection.

Pass `as_of` as a collection commit order to reconstruct the published evidence at that point, for example `get_delta(delta_id, as_of=3)` or `GET /v2/deltas/{delta_id}?as_of=3`. A cutoff before publication returns Python `None` or HTTP 404. The latest decision on each mention gives the supported identity. A disputed reference has no active identity and its decision history identifies each competing assertion and evidence delta.

To read current identity and all available source spans in Cypher, supply a receipt's `$delta` parameter.

```cypher
MATCH (d:TTGDelta {id:$delta})-[:TTG_MENTION]->(m)
OPTIONAL MATCH (m)-[:TTG_HEAD_MENTION]->(head)
WITH d,m,coalesce(head,m) AS primary
OPTIONAL MATCH (primary)-[:TTG_REFERS_TO]->(e:TTGEntity)
RETURN m.surface,d.start+m.start AS source_start,d.start+m.end AS source_end,e.id AS entity
ORDER BY source_start,source_end
```

To read the participant claims visible through `$as_of` for a v4 mention, supply its `$mention` ID. Each revision points to the source passage that supported it.

```cypher
MATCH (m:TTGMention {id:$mention})
OPTIONAL MATCH (m)-[:TTG_HEAD_MENTION]->(h)
WITH coalesce(h,m) AS primary
MATCH (primary)-[:TTG_DECISION]->(r),(evidence:TTGDelta {id:r.evidence})
WHERE evidence.collection_order <= $as_of
RETURN r.revision,r.state,r.entity,r.claims,r.asserted_entity,evidence.id,
       r.source_start,r.source_end
ORDER BY r.revision
```

## Search graph memories

Search takes an English sentence and returns ranked concepts, directed AMR triples, event facts, two-hop paths, sentence episodes, episode groups and procedures. For example, ingest “Mira thanked Jo.” and “Jo, an engineer, repaired pump P-17.” and search for “Mira thanked the engineer who repaired pump P-17.” The two-fact result identifies the person bound to both events and cites each source sentence.

Use the Neo4j connection configured above. Start Qdrant and install the pinned model weights once. The server option starts a background worker that also discovers passages ingested before retrieval was installed.

```sh
uv sync --locked
uv run text-to-graph-setup --identity --retrieval
docker compose -f compose.retrieval.yaml up -d
uv run text-to-graph-server --with-indexer
```

In another terminal, write the two sentences, check publication progress, then search.

```sh
uv run text-to-graph --port 8000 --ingest --collection demo --source-id workshop \
  "Mira thanked Jo. Jo, an engineer, repaired pump P-17."
curl -sS 'http://127.0.0.1:8000/v2/index/progress?collection=demo'
uv run text-to-graph --port 8000 --search --collection demo --kind path --k 5 \
  "Mira thanked the engineer who repaired pump P-17."
```

Ingest returns once Neo4j commits. Search reads the latest complete revision. While a collection catches up, the progress response includes `pending`, `pending_sources`, `procedures_changed`, `latest_order`, `indexed_order`, and the published `revision`. Before first publication, search returns an empty result list and a null revision. To run the worker as a separate process use `uv run text-to-graph-indexer`. For a single pass use `uv run text-to-graph-indexer --once --collection demo`. Qdrant listens on the loopback interface at port 6333. Set `TTG_QDRANT_URL` and `TTG_QDRANT_COLLECTION` consistently on reader and worker to override its address or physical collection.

The Python and HTTP interfaces accept the same search parameters. Omit `kinds` to search all memory types, or select from `concept`, `triple`, `fact`, `path`, `episode`, `group` and `procedure`. The CLI accepts repeated `--kind` arguments.

```python
from text_to_graph import indexing_progress, search_memory

print(indexing_progress("demo"))
result = search_memory("Mira thanked the engineer who repaired pump P-17.",
                       collection="demo", k=5, kinds=["path"])
for path in result["results"]:
    print(path["path_type"], path["match_status"], path["evidence"])
```

```sh
curl -sS http://127.0.0.1:8000/v2/search -H 'Content-Type: application/json' \
  -d '{"text":"Mira thanked Jo.","collection":"demo","k":5,"kinds":["fact","triple"]}'
```

**Edges and traversal.** The worker indexes native node–role–node triples and event records containing the predicate, directed participants and qualifiers. At query time the English parser supplies the pattern. Normalized sparse terms, BGE dense vectors and ColBERT token vectors each search the published index independently. Reciprocal rank fusion provides starting points. Traversal assembles two-edge paths from stored occurrences or a resolved common entity. Returned native paths include original edge orientations. Two-fact paths identify their facts, shared bindings and sentence evidence. MiniLM scores crowded traversal choices and reranks finalists. Model weights are pretrained. `supported` reports a structural match to the stored parse, `partial` identifies an incomplete binding or constraint, and `related` denotes a retrieved candidate. The parser and the upstream identity decisions affect those judgments.

**Episode hierarchy.** Each sentence is an episode. ABIT clusters the ordered sentence embeddings for one source across its passages. The dense representation of an internal group is its centroid. Its representative sentence supplies the display text and source evidence. Each group exposes its ordered `children`, `representative_id`, `leaf_count` and source offsets. In Neo4j, follow `TTG_EPISODE_CHILD` and its `ordinal` from a published group to its children, then `TTG_EPISODE_DELTA` from a leaf to the original sentence.

To inspect the immediate children in Neo4j Browser, set `$revision` to the search response's `indexed_revision` and `$group` to the group's returned `id`.

```cypher
MATCH (:TTGRetrievalGeneration {id: $revision})-[:TTG_USES_BLOCK]->(:TTGRetrievalBlock)
      -[:TTG_RECORD]->(g:TTGEpisodeGroup {record_id: $group})
MATCH (g)-[edge:TTG_EPISODE_CHILD]->(child:TTGRetrievalRecord)
OPTIONAL MATCH (child)-[:TTG_EPISODE_DELTA]->(d:TTGDelta)
RETURN edge.ordinal AS position, child.kind AS kind, child.record_id AS child_id, d.id AS delta_id
ORDER BY position
```

**Procedures.** The worker also indexes existing Neo4j `:Procedure` nodes. Supply a stable string `id` that is unique within its `collection`, plus string `name` and `text`. Optional `preconditions` and `steps` are ordered string lists. Procedure hits return the original text in `body`, plus `procedure_id`, `name`, `preconditions` and `steps`. External edits and deletions take effect at the next publication, including in collections that contain only procedures.

**Current operating limits.** ColBERT performs an exact scan within the selected revision. Search loads the published collection's graph records into memory to expand edges. The worker reuses unchanged vectors when it publishes a new snapshot. Each retained revision still consumes Qdrant storage. Size and latency measurements for the local acceptance corpus are in the [retrieval evaluation](logs/runs/20261203_151820-memory-retrieval-build/reports/index.md).

## Meaning and evaluation

AMRBART supplies the semantic relationships. The surrounding code finds English sentence boundaries, assigns document-local IDs and serializes the model’s output. Text files should contain prose. CSV tables require row and column bindings, and dialogue can require links across turns. This sentence model proposes one reading per segment. It can miss a qualification or choose the wrong attachment even when every segment decodes successfully.

In the earlier two-reader evaluation, both readers recovered all graded meaning from AMRBART on 5 of 12 unseen passages. The input included two CSV tables and two dialogue excerpts. The result measures this challenge set using its frozen segments. [Specialist comparison and blind-reader protocol](evaluation/specialists/README.md)

During the transition, both CPU and MPS reproduced the saved graphs on five short cases covering *also/only*, *when/because*, and *never getting tired of watching*. The JSON representation also round-tripped all 121 archived sentence graphs with their roots and AMR triples intact. Re-parsing the ten non-table passages from the earlier unseen set reproduced the archived graphs on eight. The sentence splitter divided the two Hamlet excerpts differently, including treating speaker abbreviations as sentences. [Regression tests](tests/test_pipeline.py) · [Saved native graphs](evaluation/specialists/amr.jsonl)

Run the active suite with `uv run --locked python -m unittest discover -s tests -v`. Installing the checkpoint enables the live model tests. The previous multilingual implementation, Python environment specification, v1 API, and tests are preserved in the [legacy project](legacy/README.md).
