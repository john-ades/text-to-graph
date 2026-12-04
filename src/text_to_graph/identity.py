"""Ground AMR participants in exact source spans and resolve candidate identities."""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from math import sqrt

from penman.constant import evaluate

PRONOUNS = {
    "he": ("he", "him", "his"),
    "she": ("she", "her", "hers"),
    "they": ("they", "them", "their", "theirs"),
    "it": ("it", "its"),
    "i": ("I", "me", "my"),
    "you": ("you", "your"),
    "we": ("we", "us", "our"),
}
STOP = set(
    "a an the of at in from on by to is was were has had as and its it s".split()
)
NONENTITY = {
    "name",
    "and",
    "or",
    "possible",
    "amr-unknown",
    "date-entity",
    "multi-sentence",
}
ID = re.compile(r"\s*\[([\w.-]+):([\w.-]+)\]")
TAG = re.compile(r"\b[A-Z]{1,8}-\d+[A-Z]?\b")
NAME_ONLY_REASON = "a standalone name does not distinguish its referent"


def words(text):
    return set(re.findall(r"\w+", text.casefold())) - STOP


@dataclass
class Mention:
    node: str | None
    start: int
    end: int
    surface: str
    kind: str
    named: bool
    introduction: bool
    description: str
    namespace: str = ""
    identifier: str = ""
    antecedents: list = field(default_factory=list)
    vector: list = field(default_factory=list)
    query: list = field(default_factory=list)
    recent: list = field(default_factory=list)
    antecedent_reason: str = "local coreference"

    anchor: str = ""
    proposals: list = field(default_factory=list)
    head: tuple | None = None
    primary: tuple | None = None
    roles: list = field(default_factory=list)
    alignment_method: str = ""
    claim: dict | None = None
    unary: str = ""
    tense: str = ""
    time_spans: list = field(default_factory=list)
    quote: tuple | None = None
    pair_scores: dict = field(default_factory=dict)
    pair_alignment: dict = field(default_factory=dict)
    evidence_kind: str = ""
    readings: list = field(default_factory=list)
    content_terms: list = field(default_factory=list)
    embedded_name: bool = False
    nonreferential: bool = False
    standalone_name: bool = False

    @property
    def variant(self):
        return self.primary is not None and self.primary != (self.start, self.end)

    @property
    def key(self):
        return " ".join(self.surface.casefold().split())

    @property
    def pronoun(self):
        return self.kind in PRONOUNS


def aligned_mentions(segment, text, *, include_nominal_arguments=False):
    if not segment.graph:
        return []
    graph = segment.graph
    parts = defaultdict(list)
    for attr in graph.attributes:
        match = re.fullmatch(r":op(\d+)", attr.role)
        if match:
            parts[attr.source].append((int(match[1]), str(evaluate(attr.value))))
    names = {
        e.source: " ".join(v for _, v in sorted(parts[e.target]))
        for e in graph.edges
        if e.role == ":name" and parts[e.target]
    }
    possible = []
    for node in graph.nodes:
        kind = node.concept
        # Some AMRs represent a concrete artifact with a predicate sense. Only align
        # its bare nominal use as an argument, preserving the native concept.
        if kind in {"report-01", "record-01", "document-01", "email-01", "invoice-01"}:
            lemma = kind.rsplit("-", 1)[0]
            if (
                node.id != graph.root
                and re.search(r"\b(?:a|an|the)\s+" + lemma + r"\b", text, re.I)
                and not any(
                    e.source == node.id and e.role.startswith(":ARG")
                    for e in graph.edges
                )
            ):
                kind = lemma
        if kind in NONENTITY or re.search(r"-\d\d$", kind):
            continue
        name = names.get(node.id)
        forms = [name] if name else PRONOUNS.get(kind, (kind.replace("-", " "),))
        if kind == "person" and not name and not re.search(r"\bperson\b", text, re.I):
            concepts = {n.id: n.concept for n in graph.nodes}
            roles = [
                concepts[e.source].rsplit("-", 1)[0]
                for e in graph.edges
                if e.target == node.id and e.role == ":ARG0" and e.source != graph.root
            ]
            role_forms = [
                f
                for role in roles
                for f in (role, role + "er", role.rstrip("e") + "er")
            ]
            if include_nominal_arguments:
                # Agent nouns in AMR frequently appear as person + a defining predicate.
                # Generate inflections only for that predicate and require an exact source span.
                for role in roles:
                    stem = role.removesuffix("e")
                    role_forms.extend(stem + ending for ending in ("ist", "or", "ant"))
                    if re.search(r"[aeiou][bdgmnprt]$", role):
                        role_forms.append(role + role[-1] + "er")
                role_forms = sorted(
                    set(role_forms), key=lambda form: (-len(form), form)
                )
            forms = [
                f
                for f in role_forms
                if re.search(r"\b(?:the|an?)\s+" + re.escape(f) + r"\b", text, re.I)
            ] or forms
        pattern = r"(?<!\w)(?:" + "|".join(re.escape(f) for f in forms) + r")(?!\w)"
        matches = list(re.finditer(pattern, text, re.I))
        if len(matches) != 1:
            continue  # A repeated spelling alone cannot align two different AMR nodes.
        m = matches[0]
        prefix, suffix = text[: m.start()], text[m.end() :]
        determiner = re.search(
            r"\b(the|an?|this|that|my|their|her|his)\s+((?:[\w-]+\s+){0,2})$",
            prefix,
            re.I,
        )
        participant = any(
            e.target == node.id
            and re.fullmatch(r":(?:ARG\d|poss|location|instrument|part|domain)", e.role)
            for e in graph.edges
        )
        if not (
            name
            or kind in PRONOUNS
            or participant
            or (determiner and node.id == graph.root)
            or (
                include_nominal_arguments
                and determiner
                and any(
                    e.target == node.id and re.fullmatch(r":op\d+", e.role)
                    for e in graph.edges
                )
            )
        ):
            continue
        surface = m[0]
        start, end = m.span()
        tagged = re.match(r"\s+([A-Z]{1,8}-\d+[A-Z]?)\b", suffix)
        if tagged and not name:
            start, end = m.end() + tagged.start(1), m.end() + tagged.end(1)
            surface = text[start:end]
        explicit = ID.match(text[end:])
        scope = ""
        ident = ""
        if explicit:
            scope, ident = explicit[1].casefold(), explicit[2]
        elif TAG.fullmatch(surface):
            owner = re.search(
                r"\b([A-Z][\w-]*(?:\s+[A-Z][\w-]*)*)['’]s\s+(?:[\w-]+\s+){0,3}$",
                text[:start],
            )
            if owner:
                scope, ident = owner[1].casefold(), surface
        introduced = bool(
            name
            or explicit
            or scope
            or (determiner and determiner[1].lower() in {"a", "an"})
        )
        description = f"{surface} ({kind}). {text}"
        possible.append(
            Mention(
                node.id,
                start,
                end,
                surface,
                kind,
                bool(name),
                introduced,
                description,
                scope,
                ident,
            )
        )
    # A parser may emit both a named entity and a nominal aligned to the same span.
    unique = {}
    for mention in sorted(
        possible, key=lambda v: (bool(v.namespace), v.named), reverse=True
    ):
        unique.setdefault((mention.start, mention.end), mention)
    return sorted(unique.values(), key=lambda v: v.start)


def compatible(m, candidate):
    if m.namespace and candidate.get("namespace"):
        if m.namespace == candidate["namespace"]:
            return m.identifier == candidate["identifier"]
        if m.identifier == candidate.get("identifier"):
            return False  # The same local tag in two different namespaces.
    return (
        m.pronoun
        or m.kind == candidate["kind"]
        or m.kind == "thing"
        or candidate["kind"] == "thing"
    )


def choose(m, candidates, anchored, rerank=None):
    allowed = [c for c in candidates if compatible(m, c)]
    trusted = [
        c
        for c in allowed
        if m.namespace
        and (m.namespace, m.identifier) == (c.get("namespace"), c.get("identifier"))
    ]
    if trusted:
        return "link", trusted[0]["id"], "scoped identifier"
    if m.standalone_name:
        # An isolated name can also receive the wrong AMR type. Its spelling
        # remains ambiguous when a previously seen entity of another type shares it.
        namesakes = any(
            m.key in alias.split() for c in candidates for alias in c["keys"]
        )
        if namesakes or anchored or not m.introduction:
            return "defer", None, NAME_ONLY_REASON
        return "create", None, "new grounded name"
    chain = [c for c in allowed if c["id"] in anchored]
    if len(chain) == 1 and len(anchored) == 1:
        return "link", chain[0]["id"], m.antecedent_reason
    if m.pronoun:
        return "defer", None, "unanchored pronoun"
    alias = [c for c in allowed if m.key in c["keys"]]
    if m.namespace:
        return "create", None, "new scoped identifier"
    if m.named and not alias and m.introduction:
        # Different grounded names need affirmative alias evidence (a scoped ID
        # or anchored coreference) before they may share an identity.
        return "create", None, "new grounded name"
    pool = alias or allowed
    distinctive = []
    query_terms = words(m.description) - words(m.surface) - words(m.kind)
    short_name = m.named and len(m.surface.split()) == 1
    if short_name:
        from spacy.lang.en.stop_words import STOP_WORDS

        query_terms -= STOP_WORDS
    contexts = [words(c["description"]) for c in pool]
    for i, c in enumerate(pool):
        shared = query_terms & contexts[i]
        alternatives = set().union(*(v for j, v in enumerate(contexts) if i != j))
        if c.get("cosine", 0) >= 0.60 and len(shared - alternatives) >= 2:
            distinctive.append(c["id"])
    if len(distinctive) == 1:
        return "link", distinctive[0], "distinctive contextual description"
    ranked = []
    for c, context in zip(pool, contexts):
        overlap = query_terms & context
        score = c.get("cosine", 0.0)
        if overlap and score > 0:
            ranked.append((score, c["id"]))
    ranked.sort(reverse=True)
    if (
        ranked
        and ranked[0][0] >= 0.80
        and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.07)
    ):
        return "link", ranked[0][1], "description and contextual similarity"
    # A one-word name can retrieve several people or objects. The write-time
    # reranker supplies no independent evidence of identity for that mention.
    if rerank and len(allowed) > 1 and not short_name:
        winner = rerank(m, allowed)
        if winner:
            return "link", winner, "experimental reranker"
    if m.introduction and not alias:
        return "create", None, "grounded introduction"
    return "defer", None, "insufficient distinguishing evidence"


def cosine(left, right):
    if not left or not right:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / max(
        1e-12, sqrt(sum(x * x for x in left) * sum(x * x for x in right))
    )


def prepare(
    segment,
    text,
    history,
    models,
    *,
    coref=True,
    dense=True,
    revisable=False,
    span_grounded=False,
    verify=False,
    select_phrase=False,
    alternatives=False,
):
    mentions = aligned_mentions(segment, text, include_nominal_arguments=revisable)
    if not mentions and not span_grounded:
        return []
    if coref:
        chunks = []
        spans = []
        offset = 0
        for item in history:
            chunks.append(item["text"])
            for old in item["mentions"]:
                spans.append((offset + old["start"], offset + old["end"], old["id"]))
            offset += len(item["text"]) + 1
        chunks.append(text)

        context = " ".join(chunks)
        prediction = None
        if verify and hasattr(models, "prediction"):
            prediction = models.prediction(context, keep_four=True)
            clusters = [
                [tuple(span) for span in group if span is not None]
                for group in prediction.get_clusters(as_strings=False)
            ]
        else:
            clusters = (
                models.short_clusters(context)
                if revisable and hasattr(models, "short_clusters")
                else models.clusters(context)
            )
        if span_grounded:
            from .grounding import analyse

            mentions = analyse(
                segment,
                text,
                (
                    (a - offset, b - offset)
                    for cluster in clusters
                    for a, b in cluster
                    if offset <= a < b <= len(context)
                ),
                select_phrase=select_phrase,
                alternatives=alternatives,
                verify=verify,
            )
        local = {(m.start, m.end): m.anchor or m.node for m in mentions}
        spans.extend(
            (offset + m.start, offset + m.end, local[m.primary or (m.start, m.end)])
            for m in mentions
        )
        if prediction is not None:
            # Multiple extents of one grammatical head are one candidate.
            by_anchor = defaultdict(list)
            for a, b, anchor in spans:
                if (a, b) in prediction.reverse_char_map:
                    by_anchor[anchor].append((a, b))
            direct = {anchor: set(extents) for anchor, extents in by_anchor.items()}
            for cluster in clusters:
                for extent in cluster:
                    a, b = extent
                    contained = {anchor for u, v, anchor in spans if a <= u < v <= b}
                    if len(contained) == 1:
                        anchor = next(iter(contained))
                        if extent not in by_anchor[anchor]:
                            by_anchor[anchor].append(extent)
            # Tokenization can include a possessive marker outside the stored
            # name. Its owner is still this anchor, including at the earlier end.
            for a, b, anchor in spans:
                for suffix in ("’", "'", "’s", "'s"):
                    extent = (a, b + len(suffix))
                    if (
                        context.startswith(suffix, b)
                        and extent in prediction.reverse_char_map
                        and extent not in by_anchor[anchor]
                    ):
                        by_anchor[anchor].append(extent)
            for m in mentions:
                if m.variant:
                    continue
                for target in by_anchor.get(m.anchor, ()):
                    for anchor, extents in by_anchor.items():
                        if anchor == m.anchor:
                            continue
                        for prior_span in extents:
                            if (
                                prior_span[1] <= offset + m.start
                                and prior_span[1] <= target[0]
                            ):
                                score = float(prediction.get_logit(prior_span, target))
                                if score > m.pair_scores.get(anchor, -float("inf")):
                                    m.pair_scores[anchor] = score
                                    m.pair_alignment[anchor] = {
                                        "target": "exact"
                                        if target in direct.get(m.anchor, ())
                                        else "contained",
                                        "antecedent": "exact"
                                        if prior_span in direct.get(anchor, ())
                                        else "contained",
                                    }
        if revisable:
            prior = [
                old["id"]
                for item in history
                for old in item["mentions"]
                if old["kind"] not in PRONOUNS
            ]
            for m in mentions:
                if m.pronoun:
                    m.recent = prior + [
                        (n.anchor or n.node)
                        for n in mentions
                        if not n.pronoun and not n.variant and n.end <= m.start
                    ]
        for cluster in clusters:
            members = set()
            for start, end in cluster:
                contained = [node for a, b, node in spans if start <= a < b <= end]
                if span_grounded:
                    exact = [node for a, b, node in spans if a == start and b == end]
                    contained = list(set(exact or contained))
                if len(contained) == 1:
                    members.add(contained[0])
            for m in mentions:
                if (m.anchor or m.node) in members:
                    m.antecedents = sorted(members - {m.anchor or m.node})
        if history and segment.graph:
            # A referential object "it" can continue a single explicit artifact
            # in the same argument role even when F-Coref omits that chain.
            for m in mentions:
                if (
                    m.kind != "it"
                    or m.antecedents
                    or not any(
                        e.target == m.node and e.role == ":ARG1"
                        for e in segment.graph.edges
                    )
                ):
                    continue
                previous = [
                    v
                    for v in history[-1]["mentions"]
                    if v.get("object")
                    and v.get("kind")
                    in {
                        "report",
                        "record",
                        "document",
                        "email",
                        "invoice",
                        "book",
                        "pump",
                    }
                ]
                if len(previous) == 1:
                    m.antecedents = [previous[0]["id"]]
                    m.antecedent_reason = (
                        "unique preceding artifact in the same argument role"
                    )
    elif span_grounded:
        from .grounding import analyse

        mentions = analyse(
            segment,
            text,
            select_phrase=select_phrase,
            verify=verify,
            alternatives=alternatives,
        )
    if span_grounded:
        ends = {m.anchor: m.end for m in mentions}
        for m in mentions:
            m.antecedents = [a for a in m.antecedents if ends.get(a, -1) <= m.start]
    for m in mentions:
        # Test the actual observed sentence. A predicted antecedent or a high
        # retrieval score cannot disambiguate a name that occurs on its own.
        m.standalone_name = bool(
            m.named
            and not m.namespace
            and len(m.surface.split()) == 1
            and not any(ch.isalnum() for ch in text[: m.start] + text[m.end :])
        )
    if dense:
        targets = [m for m in mentions if not m.pronoun and not m.variant]
        docs = [m.description for m in targets]
        vectors = models.vectors(
            docs
            + [
                "Represent this sentence for searching relevant passages: " + d
                for d in docs
            ]
        )
        for i, m in enumerate(targets):
            m.vector, m.query = vectors[i], vectors[len(targets) + i]
    return mentions
