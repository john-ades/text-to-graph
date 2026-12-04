"""Run official trained models on a labels-free input file, one model at a time."""
import argparse
import json
import logging
import os
import time
from functools import lru_cache
from pathlib import Path

root = Path("build/coref-first")
cache = Path(".cache/text-to-graph/identity").resolve()
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_CACHE=str(cache),
                  HF_DATASETS_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
parser = argparse.ArgumentParser()
parser.add_argument("arm",choices=("fcoref","lingmess","maverick","maverick-boundaries"))
parser.add_argument("--batch", default="main", choices=["main","pairs","confirm"])
args = parser.parse_args()

import torch
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
start = time.perf_counter()
if args.arm in {"fcoref","lingmess"}:
    import spacy
    from fastcoref import FCoref, LingMessCoref
    from text_to_graph.encoders import _keep_short_mentions
    logging.getLogger().setLevel(logging.ERROR)
    lang = spacy.blank("en")
    if args.arm == "fcoref":
        revision = "e91dfff12879495d882ba9460d0c5d5dd44ade59"
        model = FCoref(str(cache/"models--biu-nlp--f-coref"/"snapshots"/revision),
                       device="cpu",nlp=lang,enable_progress_bar=False)
    else:
        revision = "fa5d8a827a09388d03adbe9e800c7d8c509c3935"
        model = LingMessCoref(str(cache/"models--biu-nlp--lingmess-coref"/"snapshots"/revision),
                              device="cpu",nlp=lang,enable_progress_bar=False)
    def infer(parts):
        text = " ".join(parts)
        if args.arm == "fcoref":
            # Same hook and restoration as the current production encoder.
            original = model.model.top_lambda
            try:
                with model.model.register_forward_pre_hook(_keep_short_mentions):
                    result = model.predict(texts=[text])[0]
            finally:
                model.model.top_lambda = original
        else:
            result = model.predict(texts=[text])[0]
        return [[list(span) for span in group if span is not None]
                for group in result.get_clusters(as_strings=False)]
else:
    # Official Lightning checkpoint contains an OmegaConf configuration. Its
    # pinned LFS SHA-256 is checked by fetch.py before this local load.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    import maverick.models.maverick_model as native
    # Only cache the identical spaCy tokenizer instance between inferences.
    native.download_load_spacy = lru_cache(maxsize=1)(native.download_load_spacy)
    checkpoint = json.loads((root/"model-files.json").read_text())
    revision = checkpoint["revision"]
    model = native.Maverick(str(Path(checkpoint["path"]).parent),device="cpu")
    def infer(parts):
        text = " ".join(parts)
        if args.arm == "maverick":
            result = model.predict(text)
        else:
            tokenizer = native.download_load_spacy().tokenizer
            result = model.predict([[t.text for t in tokenizer(p)] for p in parts])
        # The native token-pair offsets are inclusive. Map each returned token
        # back to the original text without adding heading hints to the raw arm.
        spans = []
        offset = 0
        for token in result["tokens"]:
            i = text.index(token,offset)
            assert not text[offset:i].strip(),(token,text[offset:i])
            spans.append((i,i+len(token)))
            offset = i+len(token)
        assert not text[offset:].strip()
        return [[[spans[a][0],spans[b][1]] for a,b in g] for g in result["clusters_token_offsets"]]

print("LOADED",args.arm,revision,round(time.perf_counter()-start,2),flush=True)
batch_root = root if args.batch == "main" else root/args.batch
rows = json.loads((batch_root/"inputs.json").read_text())
dest = batch_root/(args.arm+".jsonl")
with dest.with_suffix(".partial").open("w") as fp:
    for n,row in enumerate(rows):
        then = time.perf_counter()
        with torch.inference_mode():
            clusters = infer(row["parts"])
        elapsed = time.perf_counter()-then
        length = len(" ".join(row["parts"]))
        assert all(0 <= a < b <= length for g in clusters for a,b in g)
        fp.write(json.dumps(dict(id=row["id"],clusters=clusters,seconds=elapsed,revision=revision))+"\n")
        fp.flush()
        if n%10 == 0 or n == len(rows)-1:
            print(n+1,"/",len(rows),row["id"],round(elapsed,3),flush=True)
dest.with_suffix(".partial").replace(dest)
