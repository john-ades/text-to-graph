"""Load the IBM checkpoint and Fairseq dependencies from the trial cache."""

from functools import lru_cache
from unittest.mock import patch


def load(root):
    import penman
    import torch
    from fairseq.models.bart import BARTModel
    from transition_amr_parser.parse import AMRParser

    torch.set_num_threads(3)
    (checkpoint,) = (root / "ibm-model").rglob("checkpoint_smatch_top5-avg.pt")

    @lru_cache(maxsize=1)
    def backbone(repo, name):
        if repo != "pytorch/fairseq" or name not in ("bart.base", "bart.large"):
            raise ValueError((repo, name))
        path = str(root / name)
        return BARTModel.from_pretrained(
            path,
            data_name_or_path=path,
            gpt2_encoder_json=str(root / "encoder.json"),
            gpt2_vocab_bpe=str(root / "vocab.bpe"),
        ).eval()

    with patch.object(torch.hub, "load", backbone):
        parser = AMRParser.from_checkpoint(
            str(checkpoint), dict_dir=str(checkpoint.parent)
        )
    backbone.cache_clear()

    @torch.no_grad()
    def parse(doc):
        sentences = [parser.tokenize(s)[0] for s in doc["segments"]]
        annotations, machines = parser.parse_docs(
            [sentences], batch_size=1, roberta_batch_size=1
        )
        raw = annotations[0]
        # Metadata can span physical lines when a labeled turn contains a newline.
        # Remove the exact upstream metadata prefix before parsing graph syntax.
        prefix = machines[0].get_amr().get_metadata()
        if not raw.startswith(prefix):
            raise ValueError("Unexpected IBM metadata framing")
        try:
            graph = penman.decode(raw[len(prefix):])
        except penman.exceptions.DecodeError as exc:
            return {"status": "invalid", "raw": raw, "reason": str(exc)}
        graph.metadata.clear()
        # Ignore inline alignment annotations in the reader view.
        from penman.surface import AlignmentMarker

        for t in graph.epidata:
            graph.epidata[t] = [
                e for e in graph.epidata[t] if not isinstance(e, AlignmentMarker)
            ]
        return {"status": "ok", "raw": raw, "graph": penman.encode(graph)}

    return parse
