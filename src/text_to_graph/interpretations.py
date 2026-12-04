"""Source-licensed readings of a mention and their earlier identity witnesses."""

import calendar
import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache

from penman.constant import evaluate

TITLES = {"mr", "mrs", "ms", "miss", "dr", "sir", "prof", "professor"}
HUMANS = {"person", "woman", "man", "boy", "girl", "human"}
PLACES = {
    "gpe",
    "loc",
    "country",
    "city",
    "state",
    "province",
    "county",
    "lake",
    "river",
    "continent",
    "island",
    "mountain",
    "ocean",
    "sea",
}
INSTITUTIONS = {
    "church",
    "university",
    "ministry",
    "diocese",
    "department",
    "government",
    "embassy",
    "republic",
}
OWNER_LABELS = {"ORG", "PERSON", "PRODUCT", "WORK_OF_ART", "EVENT", "FAC"}
FAMILY = {
    "mother",
    "father",
    "parent",
    "child",
    "son",
    "daughter",
    "husband",
    "wife",
    "spouse",
    "brother",
    "sister",
}
SPEECH = {
    "say",
    "tell",
    "testify",
    "claim",
    "recall",
    "believe",
    "write",
    "allege",
    "think",
    "argue",
    "explain",
}
MONTHS = {v.casefold(): n for n, v in enumerate(calendar.month_name) if n}
DATE = re.compile(
    r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", re.IGNORECASE
)


def normal(text):
    value = " ".join(text.casefold().replace("_", " ").split())
    return re.sub(r"[’']s$", "", value.removeprefix("the ")).strip()


@dataclass(frozen=True)
class Reading:
    form: str
    value: str
    kind: str
    start: int
    end: int
    wiki: str = ""
    container: str = ""
    facts: tuple = ()


def names_in_graph(graph):
    if not graph:
        return {}
    parts = {}
    titles = {}
    for a in graph.attributes:
        if re.fullmatch(r":op\d+", a.role):
            parts.setdefault(a.source, []).append(
                (int(a.role[3:]), str(evaluate(a.value)))
            )
        elif a.role == ":wiki":
            value = str(evaluate(a.value))
            if re.fullmatch(r"[\w][\w.'’(),-]*(?:_[\w.'’(),-]+)*", value):
                titles[a.source] = normal(value)
    kinds = {n.id: n.concept for n in graph.nodes}
    return {
        e.source: (
            kinds[e.source],
            " ".join(s for _, s in sorted(parts[e.target])),
            titles.get(e.source, ""),
        )
        for e in graph.edges
        if e.role == ":name" and e.target in parts
    }


def context_terms(doc, start, end):
    return frozenset(
        t.lemma_.casefold()
        for t in doc
        if t.is_alpha
        and not t.is_stop
        and t.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"}
        and (t.idx + len(t) <= start or t.idx >= end)
    )


def identifying_facts(root, start, end):
    """Keep occupational details attached to the participant's own clause."""
    facts = {
        "apposition " + t.lemma_.lower()
        for t in root.children
        if t.dep_ == "appos" and t.pos_ in {"NOUN", "PROPN"}
    }

    def governor(t):
        return next(
            (
                a
                for a in (t, *t.ancestors)
                if a.dep_ == "ROOT"
                or a.pos_ in {"VERB", "AUX"}
                and (
                    a.tag_ in {"VBD", "VBP", "VBZ", "MD"}
                    or any(c.dep_ in {"nsubj", "nsubjpass"} for c in a.children)
                )
            ),
            t.sent.root,
        )

    predicate = governor(root)

    def pair(a, b):
        if any(
            start <= token.idx < end or not token.is_alpha or token.is_stop
            for token in (a, b)
        ):
            return
        terms = {a.lemma_.casefold(), b.lemma_.casefold()}
        if len(terms) == 2 and not terms.intersection(
            {
                "be",
                "do",
                "have",
                "make",
                "say",
                "thing",
                "person",
                "time",
                "day",
                "year",
                "press",
                "report",
                "release",
                "statement",
            }
        ):
            facts.add("phrase " + " ".join(sorted(terms)))

    objects = []
    obliques = []
    local = {t.i for t in predicate.subtree if governor(t) == predicate}
    # A tagger can disagree on which part of a compound is the noun. Retain
    # adjacent source words and explicit noun–preposition–noun complements.
    nominal = {"NOUN", "ADJ", "VERB", "PROPN"}
    for i in sorted(local):
        left = root.doc[i]
        if left.pos_ not in nominal or i + 1 not in local:
            continue
        right = root.doc[i + 1]
        if right.pos_ in nominal and {left.pos_, right.pos_} & {"NOUN", "ADJ"}:
            pair(left, right)
        if right.pos_ == "ADP" and left.pos_ in {"NOUN", "PROPN"}:
            for obj in right.children:
                if obj.dep_ == "pobj" and obj.i in local:
                    pair(left, obj)
    for noun in predicate.subtree:
        if noun.pos_ != "NOUN" or noun.i not in local:
            continue
        for modifier in noun.children:
            if modifier.dep_ in {"compound", "amod"} and modifier.pos_ in {
                "NOUN",
                "ADJ",
                "VERB",
            }:
                pair(modifier, noun)
        if noun.head == predicate and noun.dep_ in {"dobj", "attr"}:
            objects.append(noun)
            pair(predicate, noun)
        elif noun.dep_ == "pobj" and noun.head.head == predicate:
            obliques.append(noun)
    # A publication's topic can occur either as an object plus prepositional
    # complement ("photographs wildlife for a magazine") or as a noun compound.
    for obj in objects:
        for other in obliques:
            pair(obj, other)
    return tuple(sorted(facts))


def personal_usage(token):
    verb = token.head.lemma_.lower()
    if token.dep_ == "poss":
        return verb in FAMILY
    if token.dep_ != "nsubj":
        return False
    if verb in SPEECH:
        return True
    objects = {t.lemma_.lower() for t in token.head.children if t.dep_ == "dobj"}
    following = token.doc[token.head.i + 1 : token.head.i + 3]
    if len(following) == 2 and following[0].lower_ in {"his", "her", "their"}:
        objects.add(following[1].lemma_.lower())
    return (
        verb in {"have", "lose", "carry", "show"}
        and bool(objects & {"passport", "visa", "job", "child", "husband", "wife"})
    ) or (
        verb in {"leave", "board", "disembark"}
        and bool(objects & {"ship", "plane", "train", "bus", "boat"})
    )


def attribution(doc, start, end):
    """A detached full name following a complete quoted or first-person statement."""
    span = doc.char_span(start, end)
    if span is None or len(span) < 2 or not all(t.pos_ == "PROPN" for t in span):
        return False
    prefix = doc.text[:start].rstrip()
    return (
        prefix.endswith((".", "!", "?", "”", '"'))
        and not doc.text[end:].strip(" .!?\t\n")
        and any(t.lower_ in {"i", "we", "my", "our"} for t in doc[: span.start])
    )


def describe(mention, doc, native, named_spans):
    """Derive readings from the observed phrase, its enclosing name, and its AMR node."""
    m = mention
    span = doc.char_span(m.start, m.end)
    if span is None or m.pronoun or m.nonreferential:
        return [], False
    a, b = m.start, m.end
    root = span.root
    value = normal(span.text)
    info = native.get(m.node)
    typed = info and normal(info[1]) == value
    kind = info[0] if typed else m.kind
    wiki = info[2] if typed else ""
    result = []
    if kind in PLACES and any(
        c.i < span.start
        and c.dep_ in {"amod", "compound"}
        and c.lower_
        in {
            "ancient",
            "classical",
            "medieval",
            "colonial",
            "imperial",
            "prehistoric",
            "prewar",
            "postwar",
            "former",
            "modern",
        }
        for t in span
        for c in t.children
    ):
        return [], True

    def add(form, label, typ=kind, start=a, end=b, title="", container=""):
        row = Reading(
            form,
            normal(label),
            typ,
            start,
            end,
            title,
            container,
            identifying_facts(root, start, end) if form == "name" else (),
        )
        if row.value and row not in result:
            result.append(row)

    if m.evidence_kind == "time":
        for ent in doc.ents:
            if ent.label_ != "DATE" or not (ent.start_char <= a <= b <= ent.end_char):
                continue
            match = DATE.search(ent.text)
            if not match:
                continue
            try:
                absolute = date(
                    int(match[3]), MONTHS[match[1].casefold()], int(match[2])
                )
            except ValueError:
                continue
            if value.strip(" ,") == match[1].casefold():
                add("calendar-month", absolute.isoformat()[:7], "date", a, b)
            elif span.start == ent.start and span.end == ent.end:
                add("calendar-day", absolute.isoformat(), "date", a, b)
        return result, False

    owners = [
        (u, v, name, typ)
        for u, v, name, typ in named_spans
        if u <= a
        and b <= v
        and (u < a or b < v)
        and normal(name) != value
        and not (u == a and normal(doc.text[a:v]) == value)
    ]
    # A dependency compound can expose a longer name that NER split at the last token.
    compound = any(
        t.pos_ == "PROPN"
        and c.pos_ == "PROPN"
        and c.dep_ == "compound"
        and not span.start <= c.i < span.end
        for t in span
        for c in t.children
    )
    compound |= any(
        t.pos_ == "PROPN"
        and t.dep_ == "compound"
        and t.head.pos_ == "PROPN"
        and not span.start <= t.head.i < span.end
        for t in span
    )
    owner = min(owners, key=lambda entry: entry[1] - entry[0], default=None)
    if owner and not typed:
        u, v, name, owner_kind = owner
        prefix = normal(doc.text[u:a])
        if (owner_kind in HUMANS or attribution(doc, u, v)) and value in normal(
            name
        ).split():
            add("enclosed person", name, "person", u, v)
        elif prefix.endswith(" of") and prefix.split()[0] in INSTITUTIONS:
            add("named complement", value, kind, container=normal(name))
        else:
            return [], True
    elif compound and not typed:
        return [], True

    direct = typed or any(
        ent.start == span.start
        and ent.end == span.end
        and ent.label_ in OWNER_LABELS | {"GPE", "LOC"}
        for ent in doc.ents
    )
    person = kind in HUMANS or (
        not typed
        and kind in {"proper-name", "gpe", "loc"}
        and root.ent_type_ == "PERSON"
    )
    if any(t.lower_.rstrip(".") in {"vs", "versus"} for t in span):
        person = False
    tokens = list(span)
    titled = len(tokens) >= 2 and tokens[0].lower_.rstrip(".") in TITLES
    if not owner and not person and attribution(doc, a, b):
        add("enclosed person", span.text, "person")
    elif (
        not owner
        and not person
        and len(span) == 1
        and m.named
        and kind in {"gpe", "loc", "city", "proper-name"}
        and personal_usage(root)
    ):
        add("contextual surname", span.text, "person")
    elif not owner and (typed or direct or titled) and m.named:
        group = "person" if person or titled else ("place" if kind in PLACES else kind)
        # A single NER-only organization label also covers demonyms and subsets of groups.
        if typed or group != "org" or len(span) > 1:
            add("name", span.text, group, title=wiki)
        if (person or titled) and len(tokens) >= 2:
            for t in (tokens[:1] if not titled else []) + tokens[-1:]:
                if t.is_alpha and t.pos_ == "PROPN":
                    add("person-part", t.text, "person", t.idx, t.idx + len(t))
        elif person and len(tokens) == 1:
            add("person-part", span.text, "person")
        if typed and kind == "country" and root.ent_type_ in {"GPE", "LOC"}:
            add("country", value, "country", title=wiki)
        if (
            typed
            and kind not in HUMANS | PLACES
            and any(
                t.lemma_.casefold() == kind
                and (
                    t.head == root
                    or root.head == t
                    or (t.dep_ == "appos" and t.head == root)
                )
                for t in doc
            )
        ):
            add("named description", kind, kind)
    if not owner and root.dep_ == "attr" and root.head.lemma_ == "be":
        for t in root.head.children:
            if t.dep_ == "nsubj" and t.ent_type_ in {"GPE", "LOC"}:
                add("predicated place", t.text, root.lemma_.lower())
    if not owner:
        for prep in root.children:
            if prep.dep_ == "prep" and prep.lower_ == "of":
                for obj in prep.children:
                    if obj.dep_ == "pobj" and obj.ent_type_ in {"GPE", "LOC"}:
                        add("place description", obj.text, root.lemma_.lower())
        if (
            not m.named
            and not m.introduction
            and any(c.lower_ in {"the", "this", "that"} for c in root.children)
            and not any(
                c.dep_ in {"compound", "amod", "nummod", "acl", "relcl", "prep"}
                for c in root.children
            )
        ):
            add("definite description", root.lemma_, root.lemma_.casefold())
    return result, False


def prepare_readings(doc, graph, mentions):
    native = names_in_graph(graph)
    primaries = [m for m in mentions if not m.variant]
    names = [
        (m.start, m.end, m.surface, native[m.node][0])
        for m in primaries
        if m.node in native and normal(m.surface) == normal(native[m.node][1])
    ]
    names.extend(
        (
            e.start_char,
            e.end_char,
            e.text,
            "person" if e.label_ == "PERSON" else e.label_.lower(),
        )
        for e in doc.ents
        if e.label_ in OWNER_LABELS
    )
    for m in primaries:
        m.readings, m.embedded_name = describe(m, doc, native, names)
        m.content_terms = (
            sorted(context_terms(doc, m.start, m.end)) if m.readings else []
        )


def lookup_keys(readings, sid, allow_cross=True):
    """Local partial names and descriptions never enter a global alias index."""
    result = set()
    for row in readings:
        form = {
            "definite description": "named description",
            "contextual surname": "person-part",
            "enclosed person": "name",
            "predicated place": "place description",
        }.get(row.form, row.form)
        result.add((sid, form, row.value, row.container))
        if row.form == "predicated place" and row.kind in PLACES:
            result.add((sid, "name", row.value, ""))
        if allow_cross:
            if row.form in {"country", "calendar-day", "calendar-month"}:
                result.add(("", row.form, row.value, ""))
            if row.form == "name" and row.wiki:
                result.add(("", "amr wiki", row.wiki, ""))
            if row.form == "name" and (" " in row.value or row.kind == "person"):
                result.add(("", "complete name", row.value, ""))
    return sorted(result)


def decode(row):
    data = row.get("readings")
    if data:
        return [Reading(**v) for v in json.loads(data)]
    return []


def proof(target, prior, same_source, distinguishing):
    if target.value != prior.value:
        return None
    if target.form == prior.form and target.form in {"calendar-day", "calendar-month"}:
        return "matching explicit calendar value"
    if not same_source:
        if target.form == prior.form == "country":
            return "complete country designations in both sources"
        if (
            target.form == prior.form == "name"
            and target.kind == prior.kind
            and " " in target.value
            and len(distinguishing) >= 2
            and set(target.facts).intersection(prior.facts)
        ):
            return "complete name and distinguishing source facts"
        return None
    if target.form == prior.form == "name" and target.kind == prior.kind:
        return "repeated complete name in source"
    if target.form == prior.form == "person-part":
        return "unambiguous part of a grounded person name"
    if (
        target.form == "enclosed person"
        and prior.form == "name"
        and prior.kind == "person"
    ):
        return "complete enclosing person name attested earlier in source"
    if target.form == "contextual surname" and prior.form == "person-part":
        return "personal use of a surname in an attested full name"
    if (
        target.form == "predicated place"
        and target.kind in PLACES
        and prior.form == "name"
        and prior.kind == "place"
    ):
        return "named subject of the geographic description"
    if (
        target.form in {"place description", "predicated place"}
        and prior.form in {"place description", "predicated place"}
        and target.kind == prior.kind
    ):
        return "same named place in explicit descriptions"
    if (
        target.form == prior.form == "named complement"
        and target.container == prior.container
    ):
        return "same named complement in the complete institution name"
    if target.form == "definite description" and prior.form == "named description":
        return "definite description of an explicitly named participant"
    return None


def reading_match(m, candidates, rows, sid, did, base_check, *, allow_cross, saturated):
    """Group all matching witnesses by canonical entity before choosing one."""
    if not m.readings or m.nonreferential or m.pronoun or m.namespace or saturated:
        return None
    available = {c["id"]: c for c in candidates}
    previous = [
        (r, decode(r))
        for r in rows
        if r["entity"] in available and not r.get("embedded")
    ]
    supports = {}
    for r, older in previous:
        same_source = sid == r["source"]
        if not same_source and not allow_cross:
            continue
        for target in m.readings:
            # Only the observed short form may abbreviate another, different full name.
            for prior in older:
                if prior.value != target.value:
                    continue
                if (
                    target.form == "predicated place"
                    and prior.form == "name"
                    and r["delta"] != did
                ):
                    continue
                if target.form == "contextual surname" and not any(
                    v.form == "name" and v.kind == "person" and " " in v.value
                    for v in older
                ):
                    continue
                if target.form == "person-part" and prior.form == target.form:
                    lhs = {
                        v.value
                        for v in m.readings
                        if v.form == "name"
                        and " " in v.value
                        and v.value.split()[0].rstrip(".") not in TITLES
                    }
                    rhs = {
                        v.value
                        for v in older
                        if v.form == "name"
                        and " " in v.value
                        and v.value.split()[0].rstrip(".") not in TITLES
                    }
                    if lhs and rhs and lhs.isdisjoint(rhs):
                        continue
                if r["delta"] == did and prior.end > min(target.start, m.start):
                    continue
                words = set()
                if (
                    not same_source
                    and target.form == prior.form == "name"
                    and not r.get("identical_text")
                ):
                    rival_words = set().union(
                        *(
                            s.get("terms") or []
                            for s, readings in previous
                            if s["entity"] != r["entity"]
                            and any(v.value == target.value for v in readings)
                        )
                    )
                    words = (
                        set(m.content_terms) & set(r.get("terms") or ())
                    ) - rival_words
                method = proof(target, prior, same_source, words)
                if method == "complete name and distinguishing source facts":
                    rival_facts = {
                        fact
                        for other, readings in previous
                        if other["entity"] != r["entity"]
                        for alternative in readings
                        if alternative.value == target.value
                        for fact in alternative.facts
                    }
                    if not ((set(target.facts) & set(prior.facts)) - rival_facts):
                        continue
                if not method:
                    continue
                # Do not turn a generic description into a new global name.
                quality = (
                    target.form in {"country", "calendar-month", "calendar-day"},
                    target.form == "name",
                    len(words),
                    r["ord"],
                    r["mention"],
                )
                support = (quality, method, r, prior, target, sorted(words))
                old = supports.get(r["entity"])
                if old is None or quality > old[0]:
                    supports[r["entity"]] = support
    if not supports:
        return None
    if len(supports) > 1 or (
        base_check
        and base_check["verdict"] == "supported"
        and base_check["proposed_entity"] not in supports
    ):
        return {
            "verdict": "insufficient",
            "reason": "distinct entities have supported readings",
            "rival_entities": sorted(
                set(supports)
                | (
                    {base_check["proposed_entity"]}
                    if base_check and base_check["verdict"] == "supported"
                    else set()
                )
            ),
        }
    eid, (_, method, row, prior, target, distinguishing) = next(iter(supports.items()))
    base = row["base"]
    record = {
        "verdict": "supported",
        "reason": method,
        "proposed_entity": eid,
        "scope": "within_source" if row["source"] == sid else "cross_source",
        "target_reading": asdict(target),
        "prior_reading": asdict(prior),
        "witness": {
            "source": row["source"],
            "delta": row["delta"],
            "mention": row["mention"],
            "start": base + prior.start,
            "end": base + prior.end,
        },
    }
    if distinguishing:
        record["distinguishing_lemmas"] = distinguishing
    if method == "complete name and distinguishing source facts":
        record["distinguishing_facts"] = sorted(
            set(target.facts).intersection(prior.facts)
        )
    return record


def fallback_readings(row, doc):
    """Recover a pre-policy witness from its original passage and stored native occurrence."""
    from .identity import Mention

    a, b = row["local_start"], row["local_end"]
    span = doc.char_span(a, b)
    if span is None:
        return [], False
    native = {}
    for occ in row.get("native") or ():
        for child in occ["names"]:
            ops = sorted(
                (int(k[3:]), str(evaluate(v)))
                for k, v in zip(child["roles"], child["vals"])
                if re.fullmatch(r":op\d+", k)
            )
            wiki = next(
                (
                    normal(str(evaluate(v)))
                    for k, v in zip(occ["roles"], occ["vals"])
                    if k == ":wiki" and v not in {'"-"', '"+"'}
                ),
                "",
            )
            if ops:
                native[occ["id"]] = (occ["concept"], " ".join(v for _, v in ops), wiki)
    node = next(iter(native), None)
    m = Mention(
        node,
        a,
        b,
        row["surface"],
        row["kind"],
        bool(native or span.root.pos_ == "PROPN"),
        False,
        "",
    )
    if span.root.ent_type_ in {"DATE", "TIME"}:
        m.evidence_kind = "time"
    owners = [
        (
            e.start_char,
            e.end_char,
            e.text,
            "person" if e.label_ == "PERSON" else e.label_.lower(),
        )
        for e in doc.ents
        if e.label_ in OWNER_LABELS
    ]
    return describe(m, doc, native, owners)


def compatible_complement(mention, row):
    prior = {r.container for r in decode(row) if r.form == "named complement"}
    current = {r.container for r in mention.readings if r.form == "named complement"}
    return (not prior and not current) or bool(prior & current)


@lru_cache(maxsize=128)
def original_doc(text):
    from .grounding import english
    from .identity import ID

    return english()(ID.sub(lambda match: " " * len(match[0]), text))


def prepare_witnesses(rows, text):
    for row in rows:
        row["identical_text"] = row["sentence"] == text
        if row.get("readings") is not None or not row["entity"]:
            continue
        doc = original_doc(row["sentence"])
        readings, embedded = fallback_readings(row, doc)
        row["readings"] = json.dumps([asdict(r) for r in readings])
        row["embedded"] = embedded
        row["terms"] = sorted(context_terms(doc, row["local_start"], row["local_end"]))
