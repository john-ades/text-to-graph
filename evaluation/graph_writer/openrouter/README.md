# Testing a learned graph writer with Bonsai 2 27B

**Use the complete passage as the input for the next learned writer experiment. Keep parser hints optional.** On the original English benchmark, the hosted Bonsai 2 27B encoded 34 of 47 selected meaning units from text alone and 26 with dependency hints. On the fresh documents the two conditions each encoded 12 of 41. The native attachment prototype scored higher on the original English set and lower on the fresh set. None of the three produced a fully traceable, source-supported blind paraphrase on any of the 12 fresh documents.

| Producer and input | Original English units in graph | Original units in blind paraphrase | GUM transfer targets in graph | Fresh units in graph | Fresh units in blind paraphrase |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior grounded export | 21/47 | 13/47 | 1/8 | — | — |
| Frozen native attachment prototype | 41/47 | 34/47 | 5/8 | 9/41 | 5/41 |
| Prior local Bonsai 2 9B, passage | 17/47 | 21/47 | 2/8 | — | — |
| Prior local Bonsai 2 9B, passage and hints | 27/47 | 26/47 | 3/8 | — | — |
| Hosted Bonsai 2 27B, passage | 34/47 | 26/47 | 7/8 | 12/41 | 8/41 |
| Hosted Bonsai 2 27B, passage and hints | 26/47 | 19/47 | 5/8 | 12/41 | 7/41 |

On the original benchmark, 25 of the passage-only writer's 34 encoded units reached the paraphrase. Ten of its 12 readings added a material claim the source did not support. With hints, 19 of 26 encoded units reached the paraphrase and seven of 12 readings added an unsupported claim. Requiring every selected unit to be traceable **and** every material addition to be supported left 0/12 complete readings for text alone and 1/12 for text with hints. The earlier native prototype and earlier hinted 9B system each achieved 1/12 under that same criterion.

The next comparison should hold these inputs and rubrics fixed and change one factor at a time. Test lower reasoning effort with the same completion cap on the exact hosted model to measure whether it produces more complete graphs. Then compare a stronger learned writer on the same passages and reader. Before adopting either, test a second graph-only reader on the saved graphs. The clerk example shows how a reader can reverse the meaning of a correct graph. Keep the full source and layout alongside the graph for evidence and exact reconstruction. Selected-unit coverage on short passages measures only part of what a document-preserving extractor must do.

On the nine original benchmark passages where both writers returned a graph, hints recovered **26/32** units and text alone recovered **23/32**. Only two fresh passages yielded graphs in both conditions, with 7/7 and 6/7 units respectively. These are selected subsets. The larger advantage for text alone across all English benchmark inputs reflects its higher completion rate. The experiment supports keeping parser hints available for further testing.

On the six longer fresh published passages, both writers exhausted their budgets on four passages. Only the letter about an estate yielded all selected units in both graphs. With the original fresh texts in hand, the same local reader recovered **35/41** units and produced six complete, supported readings. With hosted graphs it recovered 8/41 units from text alone and 7/41 with hints. Four of four nonempty passage-only outputs and four of five nonempty hinted outputs led to a reading with an unsupported claim. This comparison measures a major loss in the graph-to-reader pipeline as well as an imperfect reader.

The passage-only graphs fully supported four of eight authored control targets and nine of ten additional probes. The hinted graphs supported two of eight and six of ten, respectively. These are individual target relations. One success need not imply an accurate paraphrase of the entire passage. [Recompute all counts](audit.py) · [Per-document audit](results.json)

## Reliability, latency and cost

| Input to Bonsai | Valid graphs | Budget exhausted with no visible graph | Median request | p95 request | Cost on scored completions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passage | 40/51 | 11/51 | 114 s | 413 s | $0.0985 |
| Passage and parse | 31/51 | 20/51 | 185 s | 423 s | $0.1338 |

Darkbloom served all 102 scored requests for the specified model through OpenRouter. The endpoint listed `int4` quantization. The results apply to this hosted Bonsai 2 release and decoding configuration. The sum of the 102 usage receipts was **$0.232324**. The initial connectivity check and interrupted nonstreaming attempts are outside this subtotal. Five checkpointed provider errors were retried successfully. The client switched to streaming to keep long-running requests connected and retained completed calls from the first transport. The timings include the hosted request under concurrency, excluding local parsing and the local reader. [Endpoint listing](https://openrouter.ai/api/v1/models/prism-ml/ternary-bonsai-2-27b/endpoints)

The provider recorded 445,909 reasoning tokens out of 454,671 completion tokens. All 31 budget failures returned no visible graph. Among the 514 edges in the 71 valid graphs, 498 cues matched exactly one source span, 14 matched multiple spans, and two did not match. Cue alignment locates source words. Whether an edge is supported depends on its predicate, participants and scope.

## What the graph let a reader recover

- **Scientific focus.** With the passage alone, the additive version contained `discuss → qualifier → also`. The edited version contained `discuss → qualifier → only`. Both linked the discussion to aspects, the aspects to the contact situation and the situation to Eegimaa. The hinted writer succeeded on the original and exhausted its token budget on the edit.
- **The obligation on the clerk.** The hinted graph returned `retain → theme → copy`, `copy → quantifier → every` and `copy → modifier → signed`, alongside the clerk's obligation. It expressed a restriction on the copies covered by the duty. The blind reader changed this to “Every copy must be signed.” The passage-only graph attached `every` to `retain`, leaving its scope unclear.
- **Negation and shared participants.** Both graphs for “You never get tired of watching them” linked the addressee to both tiredness and watching, kept the object as “them,” and attached “never” to tiredness. One blind reading nevertheless said, “You get tired from watching them, especially when you never watch.”
- **Place across speakers.** In the short dialogue, the passage-only graph linked the question to its answer, the meeting to the kiln, the delivery of the ledger to “there,” and “there” to the kiln. That is enough structure to recover where both events are to take place. On the complete opening scene of *Macbeth*, both conditions exhausted the generation budget. Neither supplied a graph linking the heath to the planned meeting.
- **Minimal pairs beyond English focus.** The passage-only writer distinguished temporal *when* from causal *because* in the glaze example. On the Spanish pair it bound *each* or *some* to the sealed letters and kept the inventory empty, although it translated the obligated archive as a file in the *each* case. The native prototype produced identical evidence-blind graphs for the pair.
- **Layout.** The hinted German table linked West to a minimum of 2 bar and East to a maximum of 9 bar. It omitted the two empty cells. The passage-only call exhausted its budget. Reading the source directly also recovered just the two positive values.

[Passages, edges, exact cue offsets, paraphrases and individual judgments](results.json)

## Protocol

The writer was OpenRouter's `prism-ml/ternary-bonsai-2-27b`. Each of 51 inputs had one scored completion in each of two conditions, in shuffled order. Both received the complete text with punctuation, line breaks, speaker labels and table delimiters. The hinted condition additionally received token identities, surface forms, parts of speech, grammatical heads and dependency labels from the local trained parser with the language supplied. There were no semantic extraction rules, speaker assignments from the native interpreter, or native graph proposals in either writer condition. The native attachment prototype was a separate comparison.

The writer used the previous open-edge prompt, a strict JSON schema, temperature zero, seed 42, medium reasoning, and an 8,192-token completion budget. Relations and predicates were open. Each edge had a head, relation, tail and short source cue. We retained the proposed graph and checked cue offsets without rejecting semantic claims solely on the basis of a failed string match. The reference 9B study had a different inference budget and hint serialization. Differences between the studies are whole-system comparisons. [Writer prompt](../run.py) · [Hosted model](https://openrouter.ai/prism-ml/ternary-bonsai-2-27b) · [Previous results](../README.md)

The 39 earlier cases consist of the 12 English benchmark passages, eight GUM transfer sentences, eight authored controls, ten additional probes and Macbeth 1.1. The fresh set includes sentences 9–11 from six other GUM works and six original short documents, including a Spanish quantifier pair, an Italian list, a German table and Japanese dialogue. The published excerpts were reconstructed from the pinned GUM test file by joining its sentence texts with spaces. Forty-two of the 51 inputs were English. The multilingual results used supplied languages and leave automatic routing untested. All 12 fresh rubrics were written before generation. “Fresh” refers to this project's experiment. Model pretraining exposure is unknown. [Fresh units and authored texts](fresh.tsv) · [Pinned GUM source](https://github.com/UniversalDependencies/UD_English-GUM/blob/9d8458b5540235e2e2e93ea81df5bb0384968ff4/en_gum-ud-test.conllu)

Local Qwen3-4B-Instruct-2507 read the sorted semantic triples without cues, source text, document IDs or target questions. The fresh native graphs were rendered using the original evidence-blind native reader schema. A source-access control gave Qwen the original fresh text directly. The reader's output budget was 220 tokens. Both readings of the estate letter reached this cap and were graded as returned. One reviewer assessed the graph and the reading independently against the source, with the two hosted writer conditions shuffled behind labels per document. Equivalent language counted. A source detail present only inside a copied sentence did not earn structural credit for its internal relations. Paths in the audit are one-based indices into the saved links or native edges, interpreted with the connected node labels and scope attributes. Distinct graph and reader scores distinguish a missed graph relationship from a reader's inference or mistake. Supplemental cases use S for full support, P for partial, M for missing, and W for a materially wrong reading of the target.

## Archived run

This report records the earlier medium-effort experiment. Recompute its scores locally with `.venv/bin/python -m evaluation.graph_writer.openrouter.audit`. The current trial uses GPT‑4.1 through OpenRouter for read-back. [Xhigh run](xhigh/README.md)
