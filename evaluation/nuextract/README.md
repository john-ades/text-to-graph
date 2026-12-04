# NuExtract3 multilingual sentence comparison

The three arms used the native pipeline at commit `0b539b9` and the original-language answers. The production arm replaces GLiNER with a role-filling pass on Apple Silicon. Every arm processed 206 requests covering 118 different inputs. Routing, parse and English coreference fingerprints matched for every paired request. Each model stage completed or skipped as expected.

| Graph check | Native rules | Native + GLiNER | Native + NuExtract3 |
| --- | ---: | ---: | ---: |
| All checks, automatic routing | 19/88 | 19/88 | 19/88 |
| All checks, supplied language | 22/88 | 22/88 | 22/88 |
| Directed loan and polarity | 24/24 | 24/24 | 24/24 |
| False loans on unrelated controls | 0/16 | 0/16 | 0/16 |
| Held-out participant roles | 19/19 | 19/19 | 19/19 |
| Held-out scoped projections | 10/10 | 10/10 | 10/10 |

All three configurations received the same score on every paired request. The three arms recovered all expected roles and projections on the six held-out documents, with zero extra roles or projections. These checks cover canonical event answers. GLiNER also supplied entity-type, relation and sense candidates. The new graph uses parser-derived types and records unresolved role suggestions. The fixtures do not grade entity-type accuracy.

NuExtract ran 3 times across 3 requests and supplied 0 accepted role fillers. All 24 explicit-language loans were handled by the native rules, including the three Russian sentences. The 16 controls are the appointment and visit sentences in those eight languages and reuse the corresponding shared-suite graphs. The six held-out documents cover English, French and Spanish. Two reader calls were for the same French question under the two routing modes. The parser marked the question as asserted, so the validator withheld the role. In “The broker said that the museum would buy the painting,” NuExtract proposed “the museum” as the seller. The graph already identified the museum as the buyer and kept the seller proposal unresolved.

## Results by language

Each cell gives complete readings out of eight. The shared cases cover a statement, direct question, report, denial, embedded question, role reversal, appointment and visit. All three configurations tied in each language.

| Language | Automatic | Supplied |
| --- | ---: | ---: |
| English | 2/8 | 3/8 |
| French | 1/8 | 1/8 |
| Spanish | 2/8 | 2/8 |
| German | 2/8 | 2/8 |
| Arabic | 2/8 | 2/8 |
| Danish | 2/8 | 2/8 |
| Indonesian | 1/8 | 2/8 |
| Italian | 2/8 | 2/8 |
| Malay | 2/8 | 2/8 |
| Portuguese | 1/8 | 2/8 |
| Russian | 2/8 | 2/8 |

## Remaining errors

- With auto routing, 5/88 graphs contained no event trigger. 54 missed a unique expected canonical event, 66 failed its scope check, 14 contained an unsupported assertion, and 0 emitted the exact swapped lender and borrower. Missing events can fail several checks.
- With explicit routing, 3/88 graphs contained no event trigger. 51 missed a unique expected canonical event, 63 failed its scope check, 14 contained an unsupported assertion, and 0 emitted the exact swapped lender and borrower. Missing events can fail several checks.

With automatic routing, 11 of 88 sentences selected a different language than the gold label. Giving the language fixes three complete readings. Role filling can only help after an event is recognized. Scope and event discovery account for most failures here. For example, an English appointment needs an event type that these native rules do not recognize. The reader has no role-filling opportunity for that event.

## Cost of a model call

Fresh processes on an Apple A18 Pro Mac with 8 GiB of unified memory used the public Python entry point and local weights. The first request was “Nora bought a map off Zoë.” After a warmup, ten repetitions alternated that sentence with “Nora lent a map to Hugo.” Cold time includes the parser, FastCoref and any reader initialization. Peak process RSS excludes some GPU allocations. With ten observations the nearest-rank p95 is the slowest call.

| Arm | Cold purchase | Warm purchase p50 / p95 | Warm complete loan p50 / p95 | Peak RSS | Purchase seller |
| --- | ---: | ---: | ---: | ---: | --- |
| rules | 6.87 s | 0.028 / 0.032 s | 0.028 / 0.034 s | 3274 MiB | missing |
| gliner | 10.72 s | 0.117 / 0.168 s | 0.118 / 0.126 s | 3110 MiB | missing |
| nuextract | 12.14 s | 1.413 / 1.532 s | 0.180 / 0.306 s | 3328 MiB | Zoë |

Only NuExtract recovered Zoë as the seller in this separate integration check. Its seller role and derived `SOLD` edge are grounded in the original source. It is excluded from the multilingual score.

## Reproduce

From the repository root on Apple Silicon, stage the current weights and build the historical checkout in an ignored directory. Keep the two environments separate.

```sh
uv sync
uv run text-to-graph-setup
export TEXT_TO_GRAPH_MODEL_DIR="$PWD/.cache/text-to-graph"
mkdir -p build/nuextract/baseline
git archive 0b539b9 | tar -x -C build/nuextract/baseline
uv sync --project build/nuextract/baseline --locked
build/nuextract/baseline/.venv/bin/text-to-graph-setup
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for arm in gliner rules nuextract; do
  py=build/nuextract/baseline/.venv/bin/python
  if [ "$arm" = nuextract ]; then py=.venv/bin/python; fi
  "$py" evaluation/nuextract/compare.py "$arm" "build/nuextract/$arm.jsonl"
  "$py" evaluation/nuextract/timing.py "$arm" > "build/nuextract/timing-$arm.json"
done
```

The rules arm replaces GLiNER predictions with empty records in the baseline process. The grader reads native event scope, speaker and content links for attribution. It counts exact directed role and scoped projection matches. Per-request files include error categories, route, parse fingerprint and call counts. [Rules](rules.jsonl) · [GLiNER](gliner.jsonl) · [NuExtract3](nuextract.jsonl)
