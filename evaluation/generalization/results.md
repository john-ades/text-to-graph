# Native extraction and Graphiti on a local 8 GiB Mac

**Use the improved native reader. Keep Graphiti experimental.** On 96 locked questions, the native changes added 21 correct positive answers with the language supplied, with gains in all six genres. Wrong answers fell from nine to five. A paired bootstrap over the 24 documents gave a 95% interval of +12 to +32 correct answers for a sample of this size. With automatic routing, correct answers rose from 46 to 66. These gains are relative to the old full graph, which already exposed open predicates. The old compact presenter omitted all 24 selected target predicates. [Paired decisions and timings](measurements.json) · [Question bank and scoring method](README.md#reproducing-the-implementation-trial)

| Supplied language, 96 questions | Correct positive | Wrong | Correct withholding | Abstained | Precision on positive answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original native full graph | 47 | 9 | 9 | 31 | 83.9% |
| Grounded predicates and frame checks | 55 | 9 | 11 | 21 | 85.9% |
| Also qualify actions and projections | 59 | 6 | 11 | 20 | 90.8% |
| Also recognize document structure and bind speakers | 68 | 5 | 11 | 12 | 93.2% |
| Native plus direct Qwen | 68 | 5 | 11 | 12 | 93.2% |
| Native plus Graphiti and Qwen | 68 | 5 | 11 | 12 | 93.2% |

The final native reader recovered the speaker of Algernon's question, linked the subject of a state in the Spanish constitution and identified the GUM gardening instruction as a directive. It still made three unsupported assertions on the 24 status questions in each language-routing mode. The preceding scope-only stage made two. The previously established 98% unattended precision target remains above the observed precision.

## What Graphiti contributed

Graphiti 0.32.1 ran locally with embedded Relate, multilingual E5-small and 4-bit Qwen3-4B-Instruct-2507. NuExtract was tried first. Its English repair fact had a mismatched relation label, and resolution merged ownership and polishing. Qwen preserved ownership separately and correctly labeled the repair. Its polishing relation still lost the specific action. [Development outputs from both generators](generator-check.json)

Graphiti returned **15 candidate facts from 13 of 24 documents**. All 24 processing runs completed. A manual review of the raw facts awarded 36 correct positive answers, five wrong answers, four correct withholdings and 51 abstentions. This semantic review allows paraphrases and has one reviewer who knew the system identity. Graphiti's episode references supplied no native character offsets. We tested source alignment and the merged graphs separately. [Raw fact review](raw-review.tsv) · [Returned facts](measurements.json)

- Graphiti preserved the clerk's obligation to retain signed copies. During alignment, the generator picked *must* as the predicate and labeled the action asserted. The verifier rejected it.
- Graphiti changed Algernon's question about hearing music into a recommendation to listen. In a Spanish scientific passage, it changed crystallization *when* the temperature fell into crystallization *because* the temperature fell. The second error falls outside that passage's four scored questions.
- For the GUM sociologists passage, Graphiti correctly identified the action and the subject already present in the native graph. As a diagnostic, removing that native subject link and replaying the saved model response restored the link with source evidence. The unaltered graphs gained zero links or answers in either routing mode.

Direct Qwen generation under the same evidence rules also added zero answers. Median incremental processing time was **3.94 seconds** for direct generation and **18.57 seconds** for Graphiti. Their 95th percentiles were **5.46 and 33.91 seconds**. The direct arm used 24 generation calls and Graphiti used 63 including alignment. These timings share one warmed generator. Starting the server took another 14.78 seconds. The generator process peaked at 3.78 GiB RSS. The comparison host peaked at 0.58 GiB and the native process at 2.93 GiB. These are separate process peaks. The native runs, including the first cold request and both routing modes, measured 3.53 seconds median and 9.01 seconds p95. [Measurement details](measurements.json)

This experiment measures per-document extraction on short passages with a local generator. It does not establish a benefit for unattended extraction or measure Graphiti's cross-document retrieval. The 24 documents include ten authored controls and deliberately target open predicates. The genre breakdown and per-question errors are more informative than extrapolating an overall rate to arbitrary texts.

The real HTTP endpoint took 80.53 seconds for its first enriched request on “ADA: I repaired the violin.” This includes native parsing, cold model loads and verification. The single-document response matched its entry in a mixed batch. The native-only document in the batch had no enrichment field.

## Shakespeare consistency

All eight preselected speaker-attribution questions were correct on the complete *King Lear* 1.3 and *Twelfth Night* 2.2 scenes with English supplied. An identical repeat and a version with verse lines rewrapped returned the same eight answers. For example, the reader attributed *hear* to Oswald and *returns* to Malvolio. Speaker labels were present in the plain-text input. This checks attribution and layout consistency for eight distinct questions across two scenes. Character identity, figurative meaning and overall plot comprehension need their own evaluation. [Per-scene answers](scene-checks.json)

The development replay found two residual false frames. Both spatial *follow* and competitive *win* had passed the generator's yes/no sense check. The final reader also requires grammatically compatible participants and uses dictionary categories and definitions to check those readings. The public extractor passed both negative examples and the positive temporal-order and prize controls. All 75 repository tests passed. Fresh native graphs reproduced every scored decision across both routing modes. Reapplying the saved Graphiti and direct-Qwen candidates to those graphs reproduced both comparison results. [Final verification](final-check.json) · [Single and batch API check](api-check.json)

In the full opening scene of *Macbeth*, the final reader retained *won* with *battle* as its object and left its canonical frame open. For “Paddock calls,” it identified Paddock as the caller and the Second Witch as the speaker. Graphiti proposed eight facts and added zero verified readings. Both answers matched between the native and enriched runs. [Native and enriched scene answers](macbeth-check.json) · [Plain-text input](scenes/macbeth.txt)
