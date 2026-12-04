"""Stanza's English OntoNotes word-level coreference with native raw-text tokenization."""
import json
import os
import time
from pathlib import Path

root = Path("build/coref-first")
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                  HF_HUB_CACHE=str(Path(".cache/text-to-graph/identity").resolve()),
                  TOKENIZERS_PARALLELISM="false")
import torch
import stanza
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
start = time.perf_counter()
files = json.loads((root/"stanza-files.json").read_text())
revision = files["stanfordnlp/stanza-en"]["revision"]
pipeline = stanza.Pipeline("en",dir=str(root/"stanza-resources"),package=None,
        processors={"tokenize":"combined","mwt":"combined","coref":"ontonotes-singletons_roberta-large-lora"},
        use_gpu=False,download_method=None,logging_level="ERROR")
print("LOADED stanza",revision,round(time.perf_counter()-start,2),flush=True)
rows = json.loads((root/"inputs.json").read_text())
with (root/"stanza.partial").open("w") as fp:
    for i,row in enumerate(rows):
        text = " ".join(row["parts"])
        start = time.perf_counter()
        with torch.inference_mode():
            doc = pipeline(text)
        clusters = []
        for chain in doc.coref:
            group = []
            for mention in chain.mentions:
                s = doc.sentences[mention.sentence]
                if not 0 <= mention.start_word < mention.end_word <= len(s.words):
                    continue  # Zero anaphora has no written span.
                first,last = s.words[mention.start_word],s.words[mention.end_word-1]
                lo = first.start_char if first.start_char is not None else first.parent.start_char
                hi = last.end_char if last.end_char is not None else last.parent.end_char
                assert 0 <= lo < hi <= len(text)
                group.append([lo,hi])
            if group:
                clusters.append(group)
        elapsed = time.perf_counter()-start
        fp.write(json.dumps(dict(id=row["id"],revision=revision,clusters=clusters,seconds=elapsed))+"\n")
        fp.flush()
        if i%10==0 or i==len(rows)-1:
            print(i+1,"/",len(rows),row["id"],round(elapsed,3),flush=True)
(root/"stanza.partial").replace(root/"stanza.jsonl")
