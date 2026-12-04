"""Run two original-language scenes twice and with verse lines rewrapped."""

import json
import sys
from pathlib import Path

from text_to_graph import extract_graph
from text_to_graph.output import grounded_graph

SCENES = {
    "lear": [
        ("strike", "GONERIL"),
        ("wrongs", "GONERIL"),
        ("hear", "OSWALD"),
        ("tell", "GONERIL"),
    ],
    "twelfth": [
        ("arrived", "VIOLA"),
        ("returns", "MALVOLIO"),
        ("adds", "MALVOLIO"),
        ("left", "VIOLA"),
    ],
}


def rewrap(text):
    parts = []
    for line in text.splitlines():
        if (
            not parts
            or line.endswith(":")
            and line[:-1].isupper()
            or line.startswith("[")
            or parts[-1].endswith(":")
            or parts[-1].startswith("[")
        ):
            parts.append(line)
        else:
            parts[-1] += " " + line
    return "\n".join(parts)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("w") as out:
        for name, cases in SCENES.items():
            text = (
                Path(__file__).with_name("scenes").joinpath(name + ".txt").read_text()
            )
            for layout, source in [
                ("original", text),
                ("repeat", text),
                ("rewrapped", rewrap(text)),
            ]:
                graph = grounded_graph(extract_graph(source, language_code="en"))
                nodes = {n["id"]: n for n in graph.nodes}
                evidence = {s["id"]: s for s in graph.evidence}
                rows = []
                for trigger, speaker in cases:
                    answers = []
                    for n in nodes.values():
                        if n["kind"] != "event" or n["label"].lower() != trigger:
                            continue
                        span = evidence[n["evidence"][0]]
                        assert source[span["start"] : span["end"]] == span["text"]
                        answers.append(
                            nodes.get(n["scope"].get("attributed_to"), {}).get("label")
                        )
                    rows.append(
                        {
                            "trigger": trigger,
                            "speaker": speaker,
                            "answers": answers,
                            "correct": answers == [speaker],
                        }
                    )
                out.write(
                    json.dumps({"scene": name, "layout": layout, "questions": rows})
                    + "\n"
                )
                out.flush()
