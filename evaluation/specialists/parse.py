"""Run one pinned specialist from the repository root, one document at a time."""

import json
import sys
import time
from pathlib import Path

ROOT = Path("build/specialists").resolve()
OUT = Path(__file__).resolve().parent


def seq2seq(name):
    import torch

    torch.set_num_threads(3)
    path = str(ROOT / (name + "-model"))
    sys.path[:0] = [
        str(ROOT / "drs"),
        str(ROOT / "ud-boxer"),
        str(ROOT / "amr/fine-tune"),
    ]
    if name == "drs":
        from tokenization_mlm import MLMTokenizer
        from transformers import MBartForConditionalGeneration
        from ud_boxer.sbn import SBNGraph

        languages = {"en": "en_XX", "de": "de_DE", "it": "it_IT"}
        tok = MLMTokenizer.from_pretrained(path, src_lang="en_XX")
        model = MBartForConditionalGeneration.from_pretrained(path).eval()

        def parse(doc):
            tok.src_lang = languages[doc["lang"]]
            ids = tok.encode(doc["text"], return_tensors="pt")
            out = model.generate(
                ids,
                forced_bos_token_id=tok.encode("<drs>", add_special_tokens=False)[0],
                num_beams=5,
                max_length=512,
            )[0]
            raw = tok.decode(
                out.tolist(),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            row = {"raw": raw, "status": "invalid"}
            if len(out) == 512:
                row["status"] = "limit"
                return row
            try:
                graph = SBNGraph().from_string(raw)
                row["graph"] = graph.to_penman_string(strict=True)
                row["status"] = "ok"
            except Exception as exc:  # noqa: BLE001 - preserve native failures per passage
                row["reason"] = repr(exc)
            return row
    else:
        import penman
        from model_interface.tokenization_bart import AMRBartTokenizer
        from transformers import BartForConditionalGeneration

        tok = AMRBartTokenizer.from_pretrained(path)
        device = "cpu"
        model = BartForConditionalGeneration.from_pretrained(path).eval().to(device)

        def parse(doc):
            graphs, states, raw = [], [], []
            for sentence in doc["segments"]:
                ids = tok.encode(sentence) + [
                    tok.amr_bos_token_id,
                    tok.mask_token_id,
                    tok.amr_eos_token_id,
                ]
                out = model.generate(
                    torch.tensor([ids], device=device),
                    num_beams=5,
                    max_length=1024,
                    no_repeat_ngram_size=0,
                    min_length=0,
                    length_penalty=1.0,
                    decoder_start_token_id=tok.amr_bos_token_id,
                    eos_token_id=tok.amr_eos_token_id,
                )[0].tolist()
                raw.append(out)
                tokens = [tok.bos_token_id] + [
                    tok.eos_token_id if i == tok.amr_eos_token_id else i
                    for i in out[1:]
                ]
                graph, status, _ = tok.decode_amr(tokens)
                states.append("limit" if len(out) == 1024 else status.name)
                if states[-1] in ("OK", "FIXED"):
                    graphs.append(penman.encode(graph))
            usable = len(graphs) == len(states)
            return {
                "raw": raw,
                "segments": states,
                "status": "ok" if usable else "incomplete",
                "graph": "\n\n".join(graphs),
            }

    return torch.inference_mode()(parse)


def main():
    name = sys.argv[1]
    if name == "ibm":
        from ibm_parser import load

        parse = load(ROOT)
    else:
        parse = seq2seq(name)
    smoke = parse(
        {
            "lang": "en",
            "text": "A child opened the door.",
            "segments": ["A child opened the door."],
        }
    )
    print(
        "SMOKE",
        smoke.get("status"),
        smoke.get("graph"),
        smoke.get("reason"),
        flush=True,
    )
    if smoke["status"] != "ok":
        raise RuntimeError(smoke)
    dest = OUT / (name + ".jsonl")
    done = (
        {json.loads(s)["id"] for s in dest.read_text().splitlines()}
        if dest.exists()
        else set()
    )
    for doc in json.loads((OUT / "corpus.json").read_text()):
        if doc["id"] in done or name != "drs" and doc["lang"] != "en":
            continue
        start = time.monotonic()
        try:
            row = parse(doc)
        except Exception as exc:  # noqa: BLE001 - preserve native failures per passage
            row = {"status": "runtime-error", "reason": repr(exc)}
        row.update(id=doc["id"], seconds=round(time.monotonic() - start, 3))
        with dest.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(row["id"], row["status"], row["seconds"], flush=True)


if __name__ == "__main__":
    main()
