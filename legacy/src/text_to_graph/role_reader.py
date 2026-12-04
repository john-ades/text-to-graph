"""Ground generated role fillers in a parsed clause before projecting them."""

from . import models


class RoleReader:
    def __init__(self, passage):
        self.passage = passage
        self.transfer_readings = {}
        self.stage = {"status": "skipped", "calls": 0, "accepted": 0}
        passage.route["stages"]["nuextract"] = self.stage
        for name in ("nominal_events", "transfer_sense"):
            passage.route["stages"][name] = {
                "status": "skipped",
                "calls": 0,
                "candidates": 0,
            }

    def fill(self, event, frame, trigger, text, offset, options, *, scoped=True):
        """Each role maps to grammar-compatible (passage start, end, token) triples."""
        if not options:
            return {}
        self.stage["calls"] += 1
        try:
            proposals = models.read_roles(text, trigger, frame, options)
        except Exception as exc:  # noqa: BLE001 - preserve the parse on provider failures
            self.stage.update(status="unavailable", reason=str(exc))
            self.passage.builder.graph.profile["status"] = "partial"
            return {}
        if self.stage["status"] != "unavailable":
            self.stage["status"] = "complete"
        accepted = {}
        b = self.passage.builder
        for role, quote in proposals.items():
            start = text.find(quote)
            matches = [
                token
                for a, z, token in options[role]
                if (a, z) == (offset + start, offset + start + len(quote))
            ]
            if (
                scoped
                and start >= 0
                and text.find(quote, start + 1) < 0
                and len(matches) == 1
            ):
                accepted[role] = matches[0]
            else:
                b.graph.unresolved.append(
                    {
                        "kind": "role_candidate",
                        "event": event,
                        "role": role,
                        "source": "nuextract",
                        "quote": quote,
                        "evidence": b.nodes[event]["evidence"][:1],
                    }
                )
        return accepted

    def classify(self, stage_name, text, candidates, choices, instructions):
        stages = self.passage.route["stages"]
        stage = stages.setdefault(
            stage_name, {"status": "skipped", "calls": 0, "candidates": 0}
        )
        stage["calls"] += 1
        stage["candidates"] += len(candidates)
        try:
            result = models.classify_occurrences(
                text, candidates, choices, instructions
            )
        except Exception as exc:  # noqa: BLE001 - retain lexical evidence on inference failures
            stage.update(status="unavailable", reason=str(exc))
            self.passage.builder.graph.profile["status"] = "partial"
            return dict.fromkeys(candidates, "unclear")
        if stage["status"] != "unavailable":
            stage["status"] = "complete"
        readings = stage.setdefault("readings", {})
        for label in result.values():
            readings[label] = readings.get(label, 0) + 1
        return result
