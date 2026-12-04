import hashlib
import json
from pathlib import Path

import requests
from huggingface_hub import snapshot_download

repo = "sapienzanlp/maverick-mes-ontonotes"
revision = "087a90f0380ec1f20ed19732b657f53fd3542c81"
cache = Path(".cache/text-to-graph/identity").resolve()
response = requests.get(
    f"https://huggingface.co/api/models/{repo}/revision/{revision}",
    params={"blobs": "true"},
    timeout=30,
)
response.raise_for_status()
entry = next(row for row in response.json()["siblings"] if row["rfilename"] == "weights.ckpt")
snapshot = Path(snapshot_download(repo, revision=revision, cache_dir=cache, allow_patterns=["weights.ckpt", "config.yaml"]))
path = snapshot / "weights.ckpt"
digest = hashlib.sha256()
with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        digest.update(chunk)
assert path.stat().st_size == entry["size"] and digest.hexdigest() == entry["lfs"]["sha256"]
record = {"repo": repo, "revision": revision, "path": str(path), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}
Path("build/coref-first/model-files.json").write_text(json.dumps(record, indent=2) + "\n")
print(repo, revision, digest.hexdigest(), flush=True)

# Maverick's native constructor opens the backbone by its repository name.
# Populate its local "main" reference, require the registered revision, and
# run subsequent inference offline.
encoder = "microsoft/deberta-v3-large"
encoder_revision = "64a8c8eab3e352a784c658aef62be1662607476f"
backbone = Path(snapshot_download(
    encoder, revision="main", cache_dir=cache,
    allow_patterns=["config.json", "pytorch_model.bin", "spm.model", "tokenizer_config.json"],
))
assert backbone.name == encoder_revision
metadata = requests.get(f"https://huggingface.co/api/models/{encoder}/revision/{encoder_revision}",
                        params={"blobs": "true"}, timeout=30)
metadata.raise_for_status()
files = {}
for item in metadata.json()["siblings"]:
    if "lfs" in item and (backbone / item["rfilename"]).exists():
        h = hashlib.sha256()
        with (backbone / item["rfilename"]).open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                h.update(block)
        assert h.hexdigest() == item["lfs"]["sha256"]
        files[item["rfilename"]] = h.hexdigest()
record["encoder"] = {"repo": encoder, "revision": encoder_revision, "files": files}
Path("build/coref-first/model-files.json").write_text(json.dumps(record, indent=2) + "\n")
print(encoder, encoder_revision, flush=True)

record["references"] = {}
for name, tag, expected in [
    ("biu-nlp/f-coref","e91dfff12879495d882ba9460d0c5d5dd44ade59",
     "30ea6efe2bce49a857fe8aba41dcfe28b4147f77e3dec9f14100950bf4de1aa5"),
    ("biu-nlp/lingmess-coref","fa5d8a827a09388d03adbe9e800c7d8c509c3935",
     "d11d20532e7363dd1f2d13f2fc2deb5e89839dfd47733eda017f7a317a5b21af"),
]:
    path = Path(snapshot_download(name,revision=tag,cache_dir=cache,
                                  allow_patterns=["*.json","merges.txt","vocab.txt","pytorch_model.bin"]))
    h = hashlib.sha256()
    with (path/"pytorch_model.bin").open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024),b""):
            h.update(block)
    assert h.hexdigest() == expected
    record["references"][name] = {"revision":tag,"sha256":expected}
Path("build/coref-first/model-files.json").write_text(json.dumps(record, indent=2)+"\n")
