"""Select reproducible language-only calibration and test documents from UD 2.15."""

import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

TREEBANKS = {
    "en": "English-GUM",
    "fr": "French-GSD",
    "es": "Spanish-AnCora",
    "de": "German-GSD",
    "it": "Italian-ISDT",
    "da": "Danish-DDT",
    "no": "Norwegian-Bokmaal",
    "ru": "Russian-SynTagRus",
    "pt": "Portuguese-Bosque",
    "id": "Indonesian-GSD",
    "ar": "Arabic-PADT",
}
ROOT = Path("build/factual")


def collect():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for lang, bank in TREEBANKS.items():
        code = lang
        for split in ("dev", "test"):
            name = f"{code}_{bank.split('-')[1].lower()}-ud-{split}.conllu"
            url = f"https://raw.githubusercontent.com/UniversalDependencies/UD_{bank}/r2.15/{name}"
            cache = ROOT / name
            if not cache.exists():
                cache.write_bytes(urlopen(url, timeout=60).read())
            docs = {}
            document = None
            for block in cache.read_text().split("\n\n"):
                start = re.search(r"^# newdoc id = (.+)$", block, re.MULTILINE)
                if start:
                    document = start[1]
                ident = re.search(r"^# sent_id = (.+)$", block, re.MULTILINE)
                text = re.search(r"^# text = (.+)$", block, re.MULTILINE)
                if not (ident and text and 2 <= len(text[1].split()) <= 28):
                    continue
                docs.setdefault(document or ident[1], []).append((ident[1], text[1]))
            choices = sorted(
                (hashlib.sha256((split + i).encode()).hexdigest(), i, t, d)
                for d, items in docs.items()
                for i, t in items
            )
            seen = set()
            for low, high in ((2, 5), (6, 12), (13, 28)):
                count = 0
                for _, i, t, d in choices:
                    if d in seen or not low <= len(t.split()) <= high:
                        continue
                    rows.append(
                        {
                            "lang": lang,
                            "split": split,
                            "source": url,
                            "doc": d,
                            "id": i,
                            "text": t,
                        }
                    )
                    seen.add(d)
                    count += 1
                    if count == 32:
                        break
    (ROOT / "routing-data.json").write_text(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    collect()
