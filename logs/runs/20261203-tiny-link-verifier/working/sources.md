# Decision-model evidence

Local feasibility rests on the frozen Maverick checkpoint, actual model activations, and source-disjoint evaluations. The search focused on pair representations, domain shift, abstention and small contextual encoders.

- [Maverick official inference implementation](https://github.com/SapienzaNLP/maverick-coref/blob/5c1fa627021b190101b4893751fa9836e85474b1/maverick/models/model_mes.py) uses a shared encoder and computes antecedent scores.
- [End-to-end neural coreference](https://aclanthology.org/D17-1018/) learns contextual span representations and ranks potential antecedents.
- [Selective classification](https://arxiv.org/abs/1705.08500) formalizes how an acceptance threshold trades coverage for error risk.
- [Selective question answering under domain shift](https://aclanthology.org/2020.acl-main.503/) tests an auxiliary confidence predictor under distribution shift in another NLP task.
- [Deep entity matching](https://arxiv.org/abs/2004.00584) evaluates pre-trained encoders and difficult examples for record matching. These papers motivate the design. Only the local tests score this model on these links.

## Search queries

- 2026 selective prediction fine-grained coreference entity resolution small verifier pair classification rejection contradictions namesakes coreference resolution confidence ACL
- 2025 2026 small encoder mention pair coreference entity matching verifier calibration distillation selective prediction entity resolution namesake context unlike lexical overlap
- coreference resolution mention-pair binary classifier contextual span representations antecedent scores Lee end-to-end neural coreference resolution selective entity linking NIL calibrated precision paper
- M-FAC bert-tiny-finetuned-mnli official Hugging Face tiny BERT MNLI 4.4M cross encoder entity mention pair semantic inference
- 2025 2026 entity matching small language models identity matching cross encoder candidates abstain conflicting evidence er Ditto original paper hard negatives entity matching
- selective classification for deep neural networks reject option Geifman El Yaniv risk coverage selective prediction NLP calibration textual entailment HANS lexical overlap original ACL
- selective prediction entity matching identity entity resolution verifier precision coverage paired mentions 2026 source source-disjoint small text classification ACL
- entity resolution calibrated confidence real near names context false matches Ditto Deep Entity Matching with Pre-Trained Language Models primary publication
- coreference annotations mistaken links supplementary classifier mention ranking pair embeddings hard negatives Maverick MES raw scores original paper repo
- testing natural language inference lexical overlap HANS right for the wrong reasons McCoy Pavlick Linzen MNLI primary paper
- site:huggingface.co/M-FAC/bert-tiny-finetuned-mnli id2label mnli tiny BERT M-FAC
- selective prediction under domain shift NLP calibration abstain Kamath Jia Liang ACL confidence accept risk coverage unanswerable
