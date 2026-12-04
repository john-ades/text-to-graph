# A tiny decision model after Maverick-MES

**The decision model is cheap enough to run at ingestion. Its current error rate and lost links justify shadow evaluation.** The prototype scores a proposed within-source link with one dot product and can pass an uncertain decision to the graph resolver. It reuses the contextual representations from Maverick’s existing encoder pass. The learned weights and bias occupy 8,208 bytes across 2,052 parameters. [Saved model](../../../../build/tiny-link-verifier/head.npz) · [Model and threshold measurements](../../../../build/tiny-link-verifier/results.json)

## What the decision model saw

The inputs were two source-grounded mentions, the surrounding text already encoded by Maverick, the direct antecedent score, its margin over other earlier spans or the no-link score, and whether that direct score was available. The model compared the mean mention vectors by elementwise product and absolute difference. Only pairs that Maverick placed together at both exact source spans could be accepted. A deferral hands control to the graph resolver. [Feature extraction](../actions/extract.py) · [Training and decision rule](../actions/fit.py)

On the local three-thread CPU replay, capturing the model outputs, preparing the available pairs and scoring them took a median 0.15 ms per text window and 0.31 ms at the 95th percentile. The timing covered 51 graded proposals across 38 windows with at least one proposal, including the Dvořák opening. Maverick inference on those windows took a median 206 ms. These component timings exclude Neo4j and the graph fallback. [Window-level timings](../../../../build/tiny-link-verifier/cost.json)

We fitted a regularized linear classifier on 423 annotated pairs from 56 natural sources and 48 constructed training passages. Training included labeled pairs that Maverick did not propose so the classifier could learn from distinct people. Twenty different natural sources and 32 constructed calibration passages supplied the cutoff. We selected the lowest strict cutoff that excluded all wrong proposals on calibration. Training, calibration and prospective test sources were disjoint. Dvořák and every case from the previous model comparison were reserved. Instrumenting the frozen checkpoint reproduced all 84 historical cluster outputs exactly. [Registration](../run_manifest.yaml) · [Frozen inputs and labels](../working/inputs.sha256) · [Prediction parity](../../../../build/tiny-link-verifier/replay-check.json)

## Outcomes before graph fallback

| Decision on Maverick proposals | Fresh matched cases, correct / wrong links | Fresh natural prose, correct / wrong links | Previous Dvořák opening |
|---|---:|---:|---|
| Accept every proposal | 11 / 10 | 29 / 0 | Accept |
| Threshold Maverick’s direct score | 7 / 3 | 11 / 0 | Defer |
| Tiny verifier, strict calibration cutoff | **8 / 1** | **16 / 0** | **Defer** |
| Tiny verifier, fixed 0.5 cutoff | 11 / 8 | 29 / 0 | Accept |

![Correct links retained and wrong merges accepted on the prospective matched challenge and natural prose](figures/verifier.png)

The fresh matched challenge comprised 12 genuine identities and 12 explicitly distinct people. The natural-prose test comprised 24 further GUM sources with 52 labeled same-person pairs and 109 labeled different-person pairs. On the earlier matched cases, the strict verifier deferred all four of Maverick’s wrong links but retained only three of its ten correct ones. The results cover proposals with exact annotated endpoints. The constructed balance and small number of natural sources limit any production precision estimate. [All decisions and source IDs](../../../../build/tiny-link-verifier/decisions.json) · [Test passages](../../../../build/tiny-link-verifier/labels.json)

**The cutoff cannot resolve the central tradeoff by itself.** Dvořák’s correct link scored 0.936. A wrong link between two women named *Aisha King* scored 0.990, above the strict cutoff of 0.980. The passage explicitly said one received a race bib from the other and shared her name. Any cutoff that accepts Dvořák would also accept this mistake with the current scores. [Scored pairs](../../../../build/tiny-link-verifier/decisions.json)

## Implication for ingestion

Maverick would propose a mention pair, the verifier would decide whether the writer could reuse the prior entity, and deferrals would go to the existing graph resolver. This test measured the first two stages. The appropriate next trial would score a shadow verifier against actual incoming proposals, with adjudicated same-person aliases, distinct namesakes and genuinely ambiguous passages. It should measure wrong automatic writes, supported links retained and the outcome of fallback on separate sources. The existing 99% precision objective requires independent evidence on committed links. [Sources on span representations and selective prediction](../working/sources.md)

## Reproduction

From the project root, the freeze and feature scripts use the current project environment and the isolated Maverick environment from the preceding run. The fit script saves coefficients with normalization folded into them. The visualization reads the saved scores directly. [Commands](../actions/reproduce.sh)
