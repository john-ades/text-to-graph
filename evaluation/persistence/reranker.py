"""Score one JSON request per line using the isolated GLiNER environment."""

import json
import sys
from contextlib import redirect_stdout

import torch
from gliner import GLiNER


def main():
    torch.set_num_threads(2)
    with redirect_stdout(sys.stderr):
        model = GLiNER.from_pretrained(sys.argv[1], local_files_only=True).eval()
    for line in sys.stdin:
        case = json.loads(line)
        labels = list(dict.fromkeys(c["description"] for c in case["candidates"]))
        with torch.inference_mode(), redirect_stdout(sys.stderr):
            predictions = model.predict_entities(
                case["text"],
                labels,
                threshold=0.0,
                multi_label=True,
                input_spans=[[{"start": case["start"], "end": case["end"]}]],
            )
        scores = {
            p["label"]: p["score"]
            for p in predictions
            if (p["start"], p["end"]) == (case["start"], case["end"])
        }
        # Equal descriptions retain equal scores for each distinct candidate ID.
        print(
            json.dumps(
                {c["id"]: scores.get(c["description"], 0.0) for c in case["candidates"]}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
