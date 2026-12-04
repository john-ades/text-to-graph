import hashlib
import json
from pathlib import Path

import requests
from huggingface_hub import snapshot_download

root = Path("build/coref-first")
cache = Path(".cache/text-to-graph/identity").resolve()
package = "ontonotes-singletons_roberta-large-lora"
models = [
    ("stanfordnlp/stanza-en","3485d1dd01841c4cace1834d8078395a6f5e4520",
     [f"models/coref/{package}.pt","models/tokenize/combined.pt","models/mwt/combined.pt"]),
    ("roberta-large","722cf37b1afa9454edce342e7895e588b6ff1d59",
     ["model.safetensors","config.json","tokenizer.json","merges.txt","vocab.json"]),
]
records = {}
for repo,revision,files in models:
    path = Path(snapshot_download(repo,revision="main" if repo=="roberta-large" else revision,
                                 allow_patterns=files,cache_dir=cache))
    assert path.name == revision
    meta = requests.get(f"https://huggingface.co/api/models/{repo}/revision/{revision}",
                        params={"blobs":"true"},timeout=20)
    meta.raise_for_status()
    hashes = {}
    for info in meta.json()["siblings"]:
        if info["rfilename"] not in files:
            continue
        file = path/info["rfilename"]
        if "lfs" in info:
            digest = hashlib.sha256()
            with file.open("rb") as handle:
                for buf in iter(lambda:handle.read(4*1024*1024),b""):
                    digest.update(buf)
            assert digest.hexdigest() == info["lfs"]["sha256"]
            hashes[info["rfilename"]] = digest.hexdigest()
        if repo.startswith("stanford"):
            dest = root/"stanza-resources"/"en"/file.parent.name/file.name
            dest.parent.mkdir(exist_ok=True,parents=True)
            if not dest.exists():
                dest.symlink_to(file)
    records[repo] = {"revision":revision,"path":str(path),"sha256":hashes}
    print(repo,revision,flush=True)
index = requests.get("https://raw.githubusercontent.com/stanfordnlp/stanza-resources/main/resources_1.11.0.json",timeout=15)
index.raise_for_status()
(root/"stanza-resources/resources.json").write_bytes(index.content)
records["resources.json"] = hashlib.sha256(index.content).hexdigest()
(root/"stanza-files.json").write_text(json.dumps(records,indent=2)+"\n")
