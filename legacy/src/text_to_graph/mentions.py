"""Source token and phrase coverage and contextual event-noun readings."""

import re
from collections import defaultdict
from itertools import batched

from . import lexicon
from .clause_rules import ClauseSyntax, direct_question, qualify_content
from .native import Word
from .transfers import LITERAL_ITEMS

CONTENT = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON", "NUM", "X"}
PARTS = {"compound", "flat", "fixed", "amod", "nummod", "name", "prt", "quantmod"}
OBJECTS = LITERAL_ITEMS | {"notebook"}
NOUN_PROMPT = (
    "Classify what each marked noun phrase denotes here. Choose event for an occurrence, "
    "activity or process, even if questioned, reported or denied. Choose non_event for "
    "a person, place, object, document or product. Choose unclear if uncertain. "
    "Classify each marked occurrence independently. Physical position or handling supports a product reading. Duration, scheduling and performance support an event reading."
)


def syntax_sentences(p):
    lang = p.route["language"]
    if p.doc is None:
        return
    for sent in p.doc.sents:
        if hasattr(sent, "words"):
            yield ClauseSyntax(sent.words, p.source, lang), sent.text, sent.start_char
        else:
            yield (
                ClauseSyntax.from_spacy(sent, p.source, lang),
                sent.text,
                sent.start_char,
            )


def phrase_members(word, syntax):
    nominal = word.pos in {"NOUN", "PROPN", "PRON", "NUM", "X"}
    modifiers = (
        PARTS | {"det", "nmod", "poss", "case", "prep", "pobj"} if nominal else PARTS
    )
    found = {word.id}
    queue = [word.id]
    while queue:
        for child in syntax.children[queue.pop()]:
            if child.id not in found and child.dep.split(":")[0] in modifiers:
                found.add(child.id)
                queue.append(child.id)
    return found


def qualify_nominal(b, event, w, syn, records, meanings):
    ancestor = w
    visited = {w.id}
    while ancestor.head in syn.words and ancestor.head not in visited:
        ancestor = syn.words[ancestor.head]
        visited.add(ancestor.id)
        governing = next(
            (
                n
                for n in meanings[records[ancestor.id][1]]
                if b.nodes[n]["kind"] == "event"
            ),
            None,
        )
        if governing:
            parent = b.nodes[governing]
            scope = b.nodes[event]["scope"]
            scope["governed_by"] = governing
            for field in ("reported_by", "attributed_to", "condition"):
                if field in parent["scope"]:
                    scope[field] = parent["scope"][field]
            if parent["scope"]["modality"] in {
                "questioned",
                "denied",
                "prospective",
                "hypothetical",
                "embedded",
            }:
                scope["modality"] = parent["scope"]["modality"]
            if (
                w.head == ancestor.id
                and w.dep in {"obj", "dobj"}
                and parent["canonical_id"] in {"ASK", "DENY", "REPORT"}
            ):
                speaker = next(
                    (
                        e["target"]
                        for e in b.graph.edges
                        if e["source"] == governing and e["predicate"] == "SPEAKER"
                    ),
                    None,
                )
                qualify_content(b, governing, event, speaker)
            elif (
                w.head == ancestor.id
                and w.dep in {"obj", "dobj"}
                and syn.is_form(
                    ancestor, "valutare rifiutare consider refuse considerar rechazar"
                )
            ):
                b.edge(
                    governing,
                    "ACTIVITY",
                    event,
                    [records[ancestor.id][1], records[w.id][1]],
                )
                if scope["modality"] in {"unknown", "asserted"}:
                    scope["modality"] = "embedded"
            break


CALENDAR = {
    "en": "january february march april may june july august september october november december",
    "es": "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre",
    "it": "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre",
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre",
}
MAGNITUDES = "million millions billion billions millón millones millón milione milioni miliardo miliardi milliard milliards"

# A counted unit governed by a duration predicate denotes a measurement.
DURATIONS = {
    "en": ("hour minute second day week month year", "last take"),
    "fr": ("heure minute seconde jour semaine mois année an", "durer"),
    "es": ("hora minuto segundo día semana mes año", "durar"),
    "it": ("ora minuto secondo giorno settimana mese anno", "durare"),
    "pt": ("hora minuto segundo dia semana mês ano", "durar"),
    "de": ("stunde stunden minute sekunde tag woche monat jahr", "dauern"),
    "da": ("time minut sekund dag uge måned år", "vare"),
    "ru": ("час минута секунда день неделя месяц год", "длиться продолжаться"),
    "ar": ("ساعة دقيقة ثانية يوم أسبوع شهر سنة", "استغرق دام"),
    "ms": ("jam minit saat hari minggu bulan tahun", "berlangsung mengambil"),
    "id": ("jam menit detik hari minggu bulan tahun", "berlangsung memakan"),
}


def numeric_reading(word, syntax, sentence, start):
    surface = syntax.tokens[word.id]
    if surface in CALENDAR.get(syntax.lang, "").split():
        return bool(
            re.search(r"\d{1,2}\s+(?:de\s+)?$", sentence[: word.start - start])
            or re.match(r"\s+\d{1,4}\b", sentence[word.end - start :])
        )
    units, predicates = DURATIONS.get(syntax.lang, ("", ""))
    parent = syntax.words.get(word.head)
    if (
        parent
        and syntax.is_form(word, units)
        and syntax.is_form(parent, predicates)
        and (
            "Number=Dual" in word.feats
            or any(
                c.pos == "NUM" or c.dep.startswith("nummod")
                for c in syntax.children[word.id]
            )
        )
    ):
        return True
    if syntax.is_form(word, MAGNITUDES):
        return any(
            c.pos == "NUM" or c.dep == "nummod" for c in syntax.children[word.id]
        ) or bool(re.search(r"\d[\d.,]*\s+(?:de\s+)?$", sentence[: word.start - start]))
    return False


def nominal_governor(word, syntax, events):
    if word.head in events and word.dep.split(":")[0] in {"acl", "xcomp", "relcl"}:
        return word.head
    if syntax.lang != "it" or word.dep != "advcl" or "VerbForm=Inf" not in word.feats:
        return None
    markers = [
        c
        for c in syntax.children[word.id]
        if c.dep == "mark" and syntax.is_form(c, "per")
    ]
    if len(markers) != 1:
        return None
    # In "nell’ambito di un piano di ... per ...", the infinitive can
    # attach high. Require a contiguous plan phrase ending at its marker.
    for index in reversed(list(events)):
        noun = syntax.words[index]
        parent = syntax.words.get(noun.head)
        if (
            parent
            and syntax.is_form(parent, "ambito quadro")
            and syntax.is_form(noun, "piano progetto programma")
            and noun.id < markers[0].id
            and set(range(noun.id, markers[0].id)) <= phrase_members(noun, syntax)
        ):
            return index
    return None


def classify_nouns(b, reader, syn, text, start, pending, records, meanings):
    nominal_events = {}
    for batch in batched(pending, 8):
        candidates = {
            f"n{i}": (w.start - start, w.end - start) for i, (w, *_) in enumerate(batch)
        }
        descriptions = []
        for key, (word, *_) in zip(candidates, batch, strict=True):
            parent = syn.words.get(word.head)
            if not reader.passage.word_senses:
                if parent:
                    descriptions.append(
                        f"{key}: {syn.tokens[word.id]} ({word.dep} of {syn.tokens[parent.id]})"
                    )
                continue
            members = phrase_members(word, syn)
            a = min(syn.words[i].start for i in members) - start
            z = max(syn.words[i].end for i in members) - start
            context = [f"{key} phrase {text[a:z]!r}"]
            if parent:
                context.append(f"{word.dep} of {syn.tokens[parent.id]}")
            senses = lexicon.lookup(syn.lang, word.lemma, "n")
            if senses:
                categories = sorted(
                    {
                        category.removeprefix("noun.")
                        for _, _, category in senses
                        if category
                    }
                )
                context.append("possible meanings: " + ", ".join(categories))
                if len(senses) <= 3:
                    context.extend(definition for _, definition, _ in senses)
            descriptions.append(" / ".join(context))
        answers = reader.classify(
            "nominal_events",
            text,
            candidates,
            ("event", "non_event", "unclear"),
            NOUN_PROMPT + " Parsed context: " + ", ".join(descriptions),
        )
        for key, (w, span, mention, phrase) in zip(candidates, batch, strict=True):
            answer = answers[key]
            # A document modifier is positive evidence for a product reading.
            if answer == "event" and any(
                syn.is_form(c, "printed bound paperback") for c in syn.children[w.id]
            ):
                answer = "unclear"
            b.nodes[mention]["nominal_reading"] = answer
            if answer == "event":
                event = b.node(
                    "event",
                    span,
                    lemma=w.lemma,
                    scope={
                        "polarity": "unknown",
                        "modality": "questioned"
                        if direct_question(text)
                        else "unknown",
                    },
                    mapping_status="unresolved",
                    reader="nuextract",
                )
                nominal_events[w.id] = event
                qualify_nominal(b, event, w, syn, records, meanings)
                for source in dict.fromkeys((mention, phrase)):
                    b.edge(source, "MENTION_OF", event, [span])
            elif answer == "unclear":
                b.graph.unresolved.append(
                    {
                        "kind": "nominal_reading",
                        "mention": mention,
                        "evidence": [span],
                    }
                )
    for w in syn.words.values():
        governor = nominal_governor(w, syn, nominal_events)
        if governor is not None:
            for target in meanings[records[w.id][1]]:
                if b.nodes[target]["kind"] == "event":
                    parent = nominal_events[governor]
                    b.edge(
                        parent,
                        "ACTIVITY",
                        target,
                        [records[governor][1], records[w.id][1]],
                    )
                    scope = b.nodes[target]["scope"]
                    scope.setdefault("governed_by", parent)
                    if scope["modality"] in {"asserted", "unknown"}:
                        scope["modality"] = "embedded"
                    for edge in b.graph.edges:
                        if edge.get("source_event") == target:
                            edge["scope"] = scope.copy()


def attach_mentions(p, reader):
    b, base, lang = p.builder, p.route["start"], p.route["language"]
    meanings = defaultdict(list)
    for node in b.graph.nodes:
        if node["kind"] != "mention":
            for span in (
                node["evidence"] if node["kind"] == "entity" else node["evidence"][:1]
            ):
                meanings[span].append(node["id"])
    participants = {
        edge["target"]
        for edge in b.graph.edges
        if edge["predicate"]
        in {"SPEAKER", "LENDER", "BORROWER", "BUYER", "SELLER", "GIVER", "RECIPIENT"}
    }
    named_types = {t.idx: t.ent_type_ for t in p.doc} if hasattr(p.doc, "ents") else {}
    first_node = len(b.graph.nodes)
    first_edge = len(b.graph.edges)
    offset = 0

    def uncovered(start, end):
        for match in re.finditer(r"\w+|[^\w\s]", p.source[start:end]):
            a, z = start + match.start(), start + match.end()
            word = Word(1, 0, "", "X", "", a, z)
            tid, span = token(word, None)
            b.node(
                "mention",
                span,
                suffix=tid,
                form="word",
                tokens=[tid],
                mapping_status="unparsed",
            )

    def token(w, sentence):
        span = b.span(base + w.start, base + w.end, lang)
        identifier = f"t:{len(b.graph.tokens)}"
        b.graph.tokens.append(
            {
                "id": identifier,
                "evidence": span,
                "lemma": w.lemma,
                "pos": w.pos,
                "sentence": sentence,
                "dependency": w.dep,
                "features": w.feats,
            }
        )
        return identifier, span

    for syn, text, start in syntax_sentences(p):
        records = {}
        mentions = {}
        pending = []
        for w in syn.words.values():
            if w.start > offset:
                uncovered(offset, w.start)
            offset = max(offset, w.end)
            tid, span = token(w, base + start)
            records[w.id] = (tid, span)
            if w.pos in CONTENT or w.dep.split(":")[0] in {
                "aux",
                "cop",
                "neg",
                "mark",
                "case",
                "fixed",
                "compound",
            }:
                mentions[w.id] = b.node(
                    "mention", span, suffix=tid, form="word", tokens=[tid]
                )
        for w in syn.words.values():
            tid = records[w.id][0]
            b.graph.tokens[int(tid[2:])]["head"] = (
                records[w.head][0] if w.head in records and w.head != w.id else None
            )
            if w.id not in mentions:
                continue
            mention = mentions[w.id]
            tid, span = records[w.id]
            parts = phrase_members(w, syn)
            phrase = mention
            if len(parts) > 1:
                ordered = sorted(parts, key=lambda i: (syn.words[i].start, i))
                extent = b.span(
                    base + min(syn.words[i].start for i in parts),
                    base + max(syn.words[i].end for i in parts),
                    lang,
                )
                phrase = b.node(
                    "mention",
                    extent,
                    suffix="phrase-" + tid,
                    form="phrase",
                    tokens=[records[i][0] for i in ordered],
                )
                for i in ordered:
                    if i in mentions:
                        b.edge(phrase, "HAS_PART", mentions[i], [records[i][1]])
                for target in dict.fromkeys([*meanings[extent], *meanings[span]]):
                    b.edge(phrase, "MENTION_OF", target, [extent])
            for target in meanings[span]:
                b.edge(mention, "MENTION_OF", target, [span])
            named_participant = named_types.get(w.start) in {
                "PERSON",
                "PER",
            } and participants.intersection(meanings[span])
            if (
                named_participant
                or syn.temporal_complement(w)
                or numeric_reading(w, syn, text, start)
            ):
                b.nodes[mention]["nominal_reading"] = "non_event"
                continue
            if (
                (
                    w.pos == "NOUN"
                    or syn.nominal_root(w)
                    or w.pos == "PROPN"
                    and w.dep.split(":")[0] not in {"flat", "compound"}
                    and named_types.get(w.start)
                    not in {"PERSON", "PER", "GPE", "LOC", "ORG"}
                    and not participants.intersection(meanings[span])
                    or w.pos == "X"
                    and w.dep in {"nsubj", "obj", "iobj", "obl"}
                )
                and w.lemma.casefold() not in OBJECTS
                and not any(b.nodes[n]["kind"] == "event" for n in meanings[span])
            ):
                pending.append((w, span, mention, phrase))
        # Include named entities and quantities with the boundaries supplied by spaCy.
        for entity in getattr(p.doc, "ents", ()):
            if (
                entity.start_char < start
                or entity.end_char > start + len(text)
                or len(entity) < 2
            ):
                continue
            ids = [t.i + 1 for t in entity]
            span = b.span(base + entity.start_char, base + entity.end_char, lang)
            phrase = b.node(
                "mention",
                span,
                suffix="phrase-" + records[entity.root.i + 1][0],
                form="phrase",
                tokens=[records[i][0] for i in ids],
            )
            for i in ids:
                if i in mentions:
                    b.edge(phrase, "HAS_PART", mentions[i], [records[i][1]])
            for target in meanings[span]:
                b.edge(phrase, "MENTION_OF", target, [span])
        classify_nouns(b, reader, syn, text, start, pending, records, meanings)
    uncovered(offset, len(p.source))
    linked = {
        e["source"]
        for e in b.graph.edges[first_edge:]
        if e["predicate"] == "MENTION_OF"
    }
    for node in b.graph.nodes[first_node:]:
        if node["kind"] == "mention":
            node.setdefault(
                "mapping_status", "mapped" if node["id"] in linked else "unresolved"
            )


def copular_states(p):
    """Retain the lexical predicate of a copular clause with its subject."""
    b = p.builder
    base, lang = p.route["start"], p.route["language"]
    events = {n["evidence"][0]: n for n in b.graph.nodes if n["kind"] == "event"}
    for syntax, _, _ in syntax_sentences(p):
        for w in syntax.words.values():
            if w.pos not in {"NOUN", "ADJ"}:
                continue
            cop = next((c for c in syntax.children[w.id] if c.dep == "cop"), None)
            head = w
            if cop is None and w.dep in {"attr", "acomp"}:
                head = syntax.words.get(w.head)
                if head and head.lemma in {"be", "ser", "estar", "être", "sein"}:
                    cop = head
            if not cop:
                continue
            subjects = [c for c in syntax.children[head.id] if c.dep == "nsubj"]
            if len(subjects) != 1:
                continue
            anchor = b.span(base + w.start, base + w.end, lang)
            support = b.span(base + cop.start, base + cop.end, lang)
            origin = events.get(support)
            if not origin or anchor in events or origin.get("canonical_id"):
                continue
            state = b.node("event", anchor, lemma=w.lemma, scope=origin["scope"].copy())
            subject = subjects[0]
            start, end = syntax.nominal_span(subject)
            span = b.span(base + start, base + end, lang)
            original = next(
                (
                    e["target"]
                    for e in b.graph.edges
                    if e["source"] == origin["id"] and e["predicate"] == "SUBJECT"
                ),
                None,
            )
            target = original or b.node(
                "entity",
                span,
                **({"reference_status": "unresolved"} if subject.pos == "PRON" else {}),
            )
            b.edge(state, "SUBJECT", target, [anchor, support, span])
