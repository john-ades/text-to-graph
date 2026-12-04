"""Source-first English mentions. All offsets index the original Python string."""

import re
from functools import lru_cache

from .identity import ID, PRONOUNS, Mention, aligned_mentions
from .pipeline import ModelUnavailable

FORMS = {form.lower(): kind for kind, forms in PRONOUNS.items() for form in forms}
FORMS.update(
    {
        "myself": "i",
        "mine": "i",
        "himself": "he",
        "herself": "she",
        "itself": "it",
        "themselves": "they",
        "ourselves": "we",
        "ours": "we",
        "yourself": "you",
        "yourselves": "you",
        "yours": "you",
    }
)
SUBJECTS = {"nsubj", "nsubjpass"}
OBJECTS = {"obj", "dobj", "iobj"}


@lru_cache(maxsize=1)
def english():
    import spacy

    try:
        return spacy.load("en_core_web_sm")
    except OSError as exc:
        raise ModelUnavailable(
            "Resolver v4 requires the en_core_web_sm 3.8.0 model. See README."
        ) from exc


def claim_observations(doc, text, mentions):
    """Describe explicitly focused assertions, including qualifications that block a revision."""
    from .references import SINGLE_QUOTE, identifies_participant

    speakers = [
        c
        for v in doc
        if v.lemma_ in {"say", "tell", "claim", "report", "state", "write"}
        for c in v.children
        if c.dep_ == "nsubj"
    ]
    quotations = [m.span() for m in re.finditer(r'"[^"]+"|“[^”]+”', text)]
    quotations.extend(m.span() for m in SINGLE_QUOTE.finditer(text))
    correction = bool(
        re.match(r"\s*(?:correction\b|actually\b|to correct\b)", text, re.I)
    )
    for m in mentions:
        if m.variant or m.pronoun or not m.head:
            continue
        if (
            not identifies_participant(text[: m.start], text[m.end :])
            and not identifies_participant(text[: m.head[0]], text[m.head[1] :])
            and not correction
        ):
            continue
        head = doc.char_span(*m.head)
        if head is None:
            continue
        predicate = next(
            (v for v in head.root.ancestors if v.pos_ in {"VERB", "AUX"}), None
        )
        if predicate is None and not m.unary:
            continue
        quoted = any(a <= m.start and m.end <= b for a, b in quotations)
        governors = list(head.root.ancestors)
        reporting = [
            s
            for s in speakers
            if (quoted and not any(a <= s.idx < b for a, b in quotations))
            or any(
                v.head == s.head and v.dep_ in {"ccomp", "xcomp", "parataxis"}
                for v in governors
            )
        ]
        speaker = reporting[0] if len(reporting) == 1 else None
        modal = [
            t.text
            for t in doc
            if t.tag_ == "MD" or t.lower_ in {"if", "perhaps", "possibly", "maybe"}
        ]
        neg = [
            t.text for t in doc if t.dep_ == "neg" or t.lower_ in {"never", "neither"}
        ]
        # A scoped/quoted observation is available as evidence even if it cannot
        # revise the active identity. Report only an explicit speaker in the clause.
        scope = (
            "reported"
            if speaker
            else "quoted"
            if quoted
            else "qualified"
            if modal
            else "direct"
        )
        tense = m.tense
        if predicate is not None and not tense:
            finite = next(
                (
                    t
                    for t in [predicate, *predicate.children]
                    if t.tag_ in {"VBD", "VBZ", "VBP"}
                ),
                None,
            )
            tense = (
                ("past" if finite.tag_ == "VBD" else "present")
                if finite is not None
                else None
            )
        m.claim = {
            "predicate": m.unary.split("/")[0] if m.unary else predicate.lemma_,
            "tense": tense,
            "polarity": "negative" if neg else "positive",
            "negation": neg,
            "modality": modal,
            "scope": scope,
            "correction": correction,
            "valid_time_text": m.time_spans,
            "speaker_start": speaker.idx if speaker is not None else None,
            "speaker_end": speaker.idx + len(speaker) if speaker is not None else None,
        }


def event_args(graph, predicate):
    for i, edge in enumerate(graph.edges):
        if edge.source == predicate and re.fullmatch(r":ARG\d", edge.role):
            yield i, edge.role, edge.target
        elif edge.target == predicate and re.fullmatch(r":ARG\d-of", edge.role):
            yield i, edge.role[:-3], edge.source


def analyse(
    segment,
    text,
    cluster_spans=(),
    *,
    select_phrase=False,
    verify=False,
    alternatives=False,
):
    # Inline scoped identifiers are metadata; masking preserves every Unicode
    # offset and keeps the namespace and value out of the noun-phrase lattice.
    masked = ID.sub(lambda match: " " * len(match[0]), text)
    doc = english()(masked)
    graph = segment.graph
    concepts = {n.id: n.concept for n in graph.nodes} if graph else {}
    base = aligned_mentions(segment, text, include_nominal_arguments=True)
    spans = {(m.start, m.end): m for m in base}
    heads = {}
    for m in base:
        m.proposals = ["amr"]
        m.alignment_method = "unique lexical AMR match"
        span = doc.char_span(m.start, m.end)
        if span is not None:
            heads[(m.start, m.end)] = span.root

    def add(start, end, root, origin, named=False):
        while start < end and masked[start].isspace():
            start += 1
        while end > start and masked[end - 1].isspace():
            end -= 1
        if start >= end or masked[start:end] != text[start:end]:
            return
        key = start, end
        surface = text[start:end]
        kind = FORMS.get(surface.lower(), root.lemma_.lower())
        if key not in spans:
            explicit = ID.match(text[end:])
            ns, ident = (explicit[1].lower(), explicit[2]) if explicit else ("", "")
            introduced = (
                named or explicit or any(c.lower_ in {"a", "an"} for c in root.children)
            )
            if named:
                kind = root.ent_type_.lower() or "proper-name"
            elif explicit and surface.istitle():
                kind = "proper-name"
            spans[key] = Mention(
                None,
                start,
                end,
                surface,
                kind,
                named,
                bool(introduced),
                f"{surface} ({kind}). {text}",
                ns,
                ident,
            )
        m = spans[key]
        if origin not in m.proposals:
            m.proposals.append(origin)
        heads[key] = root

    for tok in doc:
        if tok.lower_ in FORMS and not (
            len(tok) > 1 and tok.is_upper and tok.pos_ not in {"PRON", "DET"}
        ):
            add(tok.idx, tok.idx + len(tok), tok, "pronoun")
    for chunk in doc.noun_chunks:
        if chunk.root.pos_ in {"NOUN", "PROPN"}:
            head = chunk.root
            add(head.idx, head.idx + len(head), head, "head", head.pos_ == "PROPN")
            add(
                chunk.start_char,
                chunk.end_char,
                head,
                "noun_phrase",
                head.pos_ == "PROPN",
            )
    for ent in doc.ents:
        if ent.root.pos_ in {"NOUN", "PROPN"}:
            add(ent.start_char, ent.end_char, ent.root, "name", True)
    for a, b in cluster_spans:
        span = doc.char_span(a, b)
        if span is not None and span.root.pos_ in {"NOUN", "PROPN", "PRON", "DET"}:
            add(a, b, span.root, "coreference", span.root.pos_ == "PROPN")

    # A noun's full phrase and head share one identity decision. Keep both offsets.
    groups = {}
    for extent, token in heads.items():
        groups.setdefault(token.i, []).append(spans[extent])
    predicate_spans = set()
    for group in groups.values():
        primary = max(
            group,
            key=lambda m: (
                bool(m.namespace),
                "amr" in m.proposals,
                "name" in m.proposals,
                "pronoun" in m.proposals,
                "head" in m.proposals,
                -(m.end - m.start),
            ),
        )
        root = heads[primary.start, primary.end]
        primary.head = (root.idx, root.idx + len(root))
        pronominal = primary.surface.casefold() in FORMS and (
            "pronoun" in primary.proposals or primary.pronoun
        )
        if pronominal:
            primary.kind = FORMS[primary.surface.casefold()]
        primary.nonreferential = pronominal and (
            root.dep_ == "expl"
            or (
                root.lower_ == "it"
                and root.dep_ in SUBJECTS
                and root.head.lemma_ == "be"
                and any(
                    c.dep_ == "acomp"
                    and any(k.dep_ in {"ccomp", "xcomp"} for k in c.children)
                    for c in root.head.children
                )
            )
            or (
                root.lower_ == "it"
                and root.head.lemma_ in {"rain", "snow", "hail", "drizzle"}
                and root.dep_ in SUBJECTS
            )
        )
        # A lexical predicate plus a matching syntactic argument can disambiguate
        # repeated participants. Never assign two equally compatible AMR nodes by order.
        predicate_ids = [
            n
            for n, c in concepts.items()
            if re.sub(r"-\d\d$", "", c) == root.head.lemma_.lower()
        ]
        if graph and len(predicate_ids) == 1 and root.dep_ in SUBJECTS | OBJECTS:
            pred = predicate_ids[0]
            args = list(event_args(graph, pred))
            roles = {":ARG0"} if root.dep_ == "nsubj" else {":ARG1", ":ARG2"}
            choices = [
                (i, node) for i, role, node in args if role in roles or len(args) == 1
            ]
            if primary.node:
                choices = [(i, n) for i, n in choices if n == primary.node]
            else:
                # Unnamed AMR persons frequently have a verbal occupational definition.
                choices = [
                    (i, n)
                    for i, n in choices
                    if concepts[n] in {primary.kind, root.lemma_.lower()}
                    or (
                        concepts[n] == "person"
                        and not pronominal
                        and any(
                            e.target == n
                            and e.role == ":ARG0"
                            and e.source != pred
                            and root.lemma_.lower().startswith(
                                concepts[e.source].split("-")[0].rstrip("e")
                            )
                            for e in graph.edges
                        )
                    )
                ]
            if len(choices) == 1:
                i, primary.node = choices[0]
                primary.alignment_method = (
                    primary.alignment_method or "predicate and syntactic argument"
                )
                primary.roles = [i]
                if concepts[primary.node] == "person" and not pronominal:
                    primary.kind = "person"
                if (
                    len(args) == 1
                    and root.dep_ == "nsubj"
                    and root.head.dep_ == "ROOT"
                    and root.head.tag_ in {"VBD", "VBP", "VBZ"}
                    and not any(
                        c.dep_ in {"aux", "auxpass", "neg"} for c in root.head.children
                    )
                ):
                    primary.unary = (
                        f"{root.head.lemma_.lower()}/subject/{root.head.tag_}"
                    )
        if graph and primary.node and not primary.unary:
            # An English past form can also be tagged as a noun in a short
            # sentence. Verify the observed token in a subject + verb context
            # and require the *same* lemma as the sole AMR root argument.
            args = list(event_args(graph, graph.root))
            if (
                len(args) == 1
                and args[0][2] == primary.node
                and re.fullmatch(
                    r"\s*(?:only\s+)?(?:(?:the|an?)\s+)?",
                    text[: primary.start],
                    re.IGNORECASE,
                )
            ):
                tail = re.fullmatch(
                    r"\s+([a-z]+)\s*[.!]?\s*", text[primary.end :], re.IGNORECASE
                )
                if tail:
                    verb = english()("It " + tail[1] + ".")[1]
                    if (
                        verb.tag_ in {"VBD", "VBZ", "VBP"}
                        and verb.dep_ == "ROOT"
                        and verb.lemma_ == re.sub(r"-\d\d$", "", concepts[graph.root])
                    ):
                        primary.unary = f"{verb.lemma_}/subject/{verb.tag_}"
                        primary.roles = [args[0][0]]
                        predicate_spans.add(primary.end + tail.start(1))
        if primary.node and not primary.roles:
            # A unique lexical node can have several incident roles (reentrancy).
            # Only attribute a role to this span if there is one possible event.
            incident = [
                (i, e)
                for i, e in enumerate(graph.edges)
                if (e.target == primary.node and re.fullmatch(r":ARG\d", e.role))
                or (e.source == primary.node and re.fullmatch(r":ARG\d-of", e.role))
            ]
            if len(incident) == 1:
                primary.roles = [incident[0][0]]
        # A grammatical head is a location within a phrase. It becomes a
        # separate mention when another detector or a native AMR supports it.
        if primary.proposals == ["head"] and not primary.node:
            phrases = [m for m in group if "noun_phrase" in m.proposals]
            if phrases:
                primary = max(phrases, key=lambda m: m.end - m.start)
                primary.head = (root.idx, root.idx + len(root))
        if (
            verify
            and root.lemma_ in {"former", "latter"}
            and any(c.lower_ == "the" for c in root.children)
        ):
            # Standalone "the latter" gets its type from the antecedent.
            primary.kind = "thing"
        if select_phrase:
            # Retain the original identity anchor. Prefer a detector-supported
            # full quotation with the same syntactic head for the reader.
            quoted = max(
                group,
                key=lambda m: (
                    "coreference" in m.proposals,
                    "noun_phrase" in m.proposals,
                    "name" in m.proposals,
                    m.end - m.start,
                ),
            )
            if (
                primary.namespace
                or not quoted.surface[0].isalnum()
                and quoted.surface[0] not in {"'", "’"}
            ):
                quoted = primary
            primary.quote = (quoted.start, quoted.end)
        if (
            root.tag_ in {"RB", "MD"}
            and root.lemma_ in {"not", "can", "will"}
            or root.lower_ in {"n't", "n’t"}
        ):
            primary.evidence_kind = "function word"
        elif root.lemma_ in {"lot", "number", "amount"} and any(
            c.lower_ == "of" for c in root.children
        ):
            primary.evidence_kind = "quantity"
        elif root.ent_type_ in {"DATE", "TIME"}:
            primary.evidence_kind = "time"
        elif root.head.lemma_ == "be" and any(
            c.lower_ in {"it", "this", "that"}
            for c in root.head.children
            if c.dep_ in SUBJECTS
        ):
            primary.evidence_kind = "anaphoric predicate"
        elif any(c.lower_ in {"a", "an"} for c in root.children):
            primary.evidence_kind = "indefinite"
        elif root.pos_ == "PROPN":
            primary.evidence_kind = "name"
        else:
            primary.evidence_kind = "nominal"
        for m in group:
            if m is not primary and m.proposals == ["head"] and primary.node is None:
                spans.pop((m.start, m.end))
                continue
            m.head = primary.head
            m.primary = primary.start, primary.end
            if m is not primary:
                m.node, m.kind, m.roles = primary.node, primary.kind, primary.roles
                m.nonreferential = primary.nonreferential
    spans = {
        k: m
        for k, m in spans.items()
        if not (m.head and m.head[0] in predicate_spans and "amr" not in m.proposals)
    }
    times = [ent.text for ent in doc.ents if ent.label_ in {"DATE", "TIME"}]
    for m in spans.values():
        m.time_spans = times
        if m.unary:
            m.tense = "past" if m.unary.endswith("/VBD") else "present"
        m.primary = m.primary or (m.start, m.end)
        m.anchor = f"{segment.id}.span-{m.start}-{m.end}"
    if alternatives:
        from .interpretations import prepare_readings

        prepare_readings(doc, graph, spans.values())
    claim_observations(doc, text, spans.values())
    return sorted(
        spans.values(),
        key=lambda m: (m.primary[0], m.primary[1], m.variant, m.start, m.end),
    )
