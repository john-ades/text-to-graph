"""Compare at most two local parses for short, ambiguous automatic routes."""

import json
import unicodedata
from functools import lru_cache
from pathlib import Path

from . import lexicon
from .catalog import ROUTES
from .clause_rules import ClauseSyntax
from .native import LOANS
from .transfers import frame_for
from .vocabulary import FRAMES

NEIGHBORS = {"id": "ms", "ms": "id", "es": "pt", "pt": "es", "no": "da", "da": "no"}
# Function words and inflections that distinguish the overlapping language pairs.
CUES = {
    "pt": {"uma", "não", "pergunta", "empresta", "empreste", "um", "pela", "pelos"},
    "es": {"una", "pregunta", "presta", "al", "del", "los"},
    "id": {"apakah", "bahwa", "mengunjungi", "jawaban"},
    "ms": {"adakah", "bahawa", "melawat", "kelab", "jawapan"},
    "da": {"siger", "ikke", "låner"},
    "no": {"sier", "ikke"},
}


@lru_cache(maxsize=1)
def thresholds():
    return json.loads(Path(__file__).with_name("route_thresholds.json").read_text())


def cutoff(text):
    words = len(text.split())
    return thresholds()["short" if words <= 5 else "medium" if words <= 12 else "long"]


def alternate(choices, text=None):
    lead = choices[0]
    if lead["score"] >= (cutoff(text) if text is not None else 0.80):
        return None
    neighbor = NEIGHBORS.get(lead["lang"])
    available = [c for c in choices[1:] if c["lang"] in ROUTES]
    if not available:
        return None
    second = available[0]
    if neighbor and (
        second["lang"] == neighbor
        or lead["lang"] in {"ms", "id"}
        and lead["score"] < 0.65
    ):
        return next((c for c in available if c["lang"] == neighbor), second)
    if (
        text is not None
        or lead["score"] < 0.5
        and second["score"] >= 0.6 * lead["score"]
    ):
        return second
    return None


def evidence(doc, lang, text, *, other=None):
    grammar = 0
    supported = 0
    forms = set()
    lexical = set()
    for sent in doc.sents:
        syntax = (
            ClauseSyntax(sent.words, text, lang)
            if hasattr(sent, "words")
            else ClauseSyntax.from_spacy(sent, text, lang)
        )
        forms.update(syntax.tokens.values())
        for word in syntax.words.values():
            if word.pos in {"NOUN", "VERB"} and lexicon.lookup(
                lang, word.lemma, "v" if word.pos == "VERB" else "n"
            ):
                lexical.add(word.lemma)
        for w in syntax.words.values():
            if w.pos != "VERB" and not (
                w.pos == "X"
                and (
                    syntax.speech(w)
                    or frame_for(lang, w.lemma)
                    or lang in LOANS
                    and syntax.is_form(w, LOANS[lang][0])
                )
            ):
                continue
            args = [
                (c.dep.split(":")[0], c.start, c.end)
                for c in syntax.children[w.id]
                if c.dep.split(":")[0] in {"nsubj", "obj", "dobj", "iobj", "obl"}
            ]
            subject = any(dep == "nsubj" for dep, _, _ in args)
            grammar += int(subject) + int(subject and len(args) > 1)
            binding = frame_for(lang, w.lemma)
            if lang in LOANS and syntax.is_form(w, LOANS[lang][0]):
                binding = ("LOAN", "LENDER", "ITEM")
            elif lang in {"fr", "en", "es"}:
                binding = FRAMES.get(w.lemma, binding)
            reading = binding[0] if binding else syntax.speech(w)
            if reading:
                supported += int(subject)
    # These contrasts were defined for specific confusable pairs. A Spanish
    # article can distinguish Spanish from Portuguese while also being Italian.
    cues = len(forms & CUES.get(lang, set())) if NEIGHBORS.get(lang) == other else 0
    if lang == "ms" and "sama ada" in text.casefold():
        cues += 3
    script = {"ar": "ARABIC", "ru": "CYRILLIC"}.get(lang)
    letters = [unicodedata.name(c, "") for c in text if c.isalpha()]
    incompatible = script and letters and not any(script in n for n in letters)
    return (
        3 * cues
        + grammar
        + supported
        + min(2, len(lexical))
        - (4 if incompatible else 0)
    )


def retain_agreement(primary, other, route):
    """Keep source mentions and only the factual answers both interpretations support."""
    start, end = route["start"], route["end"]
    alt = other.nodes if other else {}
    alt_edges = other.edges if other else set()
    disputed = set()
    extra = any(
        role not in {"HAS_PART", "MENTION_OF"}
        and (source, role, target, event) not in primary.edges
        for source, role, target, event in alt_edges
    )
    nominal_readings = {
        n["evidence"][0]: n["nominal_reading"]
        for n in alt.values()
        if "nominal_reading" in n
    }
    for node in primary.graph.nodes:
        span = primary.spans[node["evidence"][0]]
        if not start <= span["start"] < end:
            continue
        if node.get("nominal_reading") in {"event", "non_event"}:
            # Parser token IDs can differ even when the source occurrence agrees.
            other_reading = nominal_readings.get(node["evidence"][0])
            if node["nominal_reading"] != other_reading:
                node["nominal_reading"] = "unclear"
                extra = True
        if node["kind"] != "event":
            continue
        event = node["id"]
        comparison = alt.get(event, {})
        fields = []
        for field in ("canonical_id", "sense_id"):
            if node.get(field) is not None and node.get(field) != comparison.get(field):
                node[field] = None
                fields.append(field)
        if node["canonical_id"] is None:
            node["mapping_status"] = "unresolved"
        scope = node["scope"]
        for field in list(scope):
            if scope[field] != comparison.get("scope", {}).get(field):
                if field in {"modality", "polarity"}:
                    scope[field] = "unknown"
                else:
                    scope.pop(field)
                fields.append(field)
        if fields or not comparison:
            disputed.add(event)
            primary.graph.unresolved.append(
                {
                    "kind": "routing_disagreement",
                    "event": event,
                    "fields": fields,
                    "evidence": node["evidence"][:1],
                }
            )
    kept = []
    removed = 0
    for edge in primary.graph.edges:
        source, target = edge["source"], edge["target"]
        node = primary.nodes[edge.get("source_event") or source]
        anchor = primary.spans[node["evidence"][0]]["start"]
        key = (source, edge["predicate"], target, edge.get("source_event"))
        if (
            start <= anchor < end
            and edge["predicate"] not in {"MENTION_OF", "HAS_PART"}
            and (key not in alt_edges or edge.get("source_event") in disputed)
        ):
            primary.graph.unresolved.append(
                {
                    "kind": "routing_role",
                    "source": source,
                    "role": edge["predicate"],
                    "target": target,
                    "evidence": edge["evidence"],
                }
            )
            removed += 1
        else:
            kept.append(edge)
    primary.graph.edges[:] = kept
    primary.edges = {
        (e["source"], e["predicate"], e["target"], e.get("source_event")) for e in kept
    }
    route["routing_decision"] = (
        "inconclusive"
        if removed or disputed or extra or not other
        else "shared_reading"
    )
    route["routing_status"] = "tentative"
    primary.graph.profile["status"] = "partial"
