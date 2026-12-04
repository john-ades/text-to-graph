"""Bind clause-local arguments, then project accepted roles into directed edges."""

import re
from collections import defaultdict
from itertools import pairwise

from . import lexicon
from .clause_rules import VOCAB, ClauseSyntax, qualify_content
from .transfers import DEFINITIONS, belief_reading, frame_for, literal, word_mention
from .vocabulary import CONCEPTS, FRAMES, PROJECTIONS, WEEKDAYS


def child(token, *deps):
    return next((c for c in token.children if c.dep_ in deps), None)


PASSIVE_SUBJECT = {"nsubjpass", "nsubj:pass"}
# Control verbs license an understood subject for their infinitive.
OBJECT_CONTROL = {
    "choose",
    "select",
    "appoint",
    "hire",
    "instruct",
    "order",
    "persuade",
    "invite",
    "allow",
    "require",
    "force",
    "encourage",
    "ask",
    "tell",
    "choisir",
    "autoriser",
    "forcer",
    "inviter",
    "persuader",
    "elegir",
    "autorizar",
    "obligar",
    "invitar",
    "persuadir",
}
SUBJECT_CONTROL = {
    "want",
    "offer",
    "plan",
    "hope",
    "try",
    "promise",
    "refuse",
    "agree",
    "decide",
    "intend",
    "attempt",
    "seek",
    "begin",
    "vouloir",
    "espérer",
    "promettre",
    "essayer",
    "refuser",
    "décider",
    "querer",
    "esperar",
    "prometer",
    "intentar",
    "negarse",
    "decidir",
}


def controller(verb, speech):
    parent = verb.head
    subject = child(parent, "nsubj", *PASSIVE_SUBJECT)
    if verb.dep_ == "xcomp":
        if parent.lemma_ in OBJECT_CONTROL:
            if subject is not None and subject.dep_ in PASSIVE_SUBJECT:
                return subject
            return child(parent, "dobj", "obj", "iobj")
        if parent.lemma_ in SUBJECT_CONTROL:
            return subject
    if (
        verb.dep_ == "conj"
        and subject is not None
        and (subject.dep_ == "nsubj" or "Part" in verb.morph.get("VerbForm"))
    ):
        return subject
    if (
        speech
        and verb.dep_ == "advcl"
        and verb.tag_ == "VBG"
        and child(verb, "mark") is None
        and subject is not None
        and subject.dep_ == "nsubj"
    ):
        return subject
    return None


def preps(token):
    for c in token.children:
        if c.pos_ == "ADP":
            obj = child(c, "pobj", "pcomp")
            if obj is not None:
                yield c.lower_, obj
        else:
            case = child(c, "case")
            if case is not None:
                yield case.lower_, c


def prep(token, key):
    return next((obj for word, obj in preps(token) if word == key), None)


def attached_recipient(goods):
    if goods.dep_ not in {"obj", "dobj"}:
        return None
    lemma = goods.head.lemma_.lower()
    frame = FRAMES.get(lemma) or frame_for(goods.doc.lang_, lemma)
    if not frame or frame[1] not in {"GIVER", "LENDER", "SELLER"}:
        return None
    for marker, recipient in preps(goods):
        if marker in {"à", "a"} and recipient.ent_type_ in {"PER", "PERSON"}:
            return recipient
    return None


def phrase(token):
    """The nominal core, excluding attached clauses and prepositional modifiers."""
    parts = [token]
    recipient = attached_recipient(token)
    for c in token.children:
        if (
            c.dep_ in {"compound", "amod", "flat", "flat:name", "nummod", "nmod"}
            and c.pos_ != "PRON"
            and c != recipient
        ):
            parts.extend(c.subtree)
    if token.lemma_.lower() in {"city", "university", "unión", "department"}:
        complement = prep(token, "of")
        if complement is not None:
            parts.extend(phrase(complement))
    return token.doc[min(t.i for t in parts) : max(t.i for t in parts) + 1]


def contextual_arguments(frame, subject, obj, passive):
    """Require participants compatible with the specialized English frame."""
    if frame == "AWARD":
        prize = subject if passive else obj
        if prize is None:
            return False
        if prize.lemma_.casefold() in {"award", "prize", "medal", "trophy", "title"}:
            return True
        return any(
            category not in {"noun.act", "noun.event"}
            and re.search(
                r"\b(award|prize|trophy|honou?r bestowed|token of victory)\b",
                gloss,
                re.IGNORECASE,
            )
            for _, gloss, category in lexicon.lookup("en", prize.lemma_, "n")
        )
    for participant in (subject, obj):
        if participant is None or participant.ent_type_ in {
            "PERSON",
            "GPE",
            "LOC",
            "ORG",
        }:
            return False
        if (
            participant.ent_type_ in {"EVENT", "DATE", "TIME"}
            or participant.pos_ == "VERB"
        ):
            continue
        if not any(
            category
            in {
                "noun.event",
                "noun.act",
                "noun.process",
                "noun.phenomenon",
                "noun.state",
                "noun.time",
            }
            for _, _, category in lexicon.lookup("en", participant.lemma_, "n")
        ):
            return False
    return True


class Interpretation:
    def __init__(self, builder, doc, offset, lang, clusters, reader):
        self.b, self.doc, self.offset, self.lang = builder, doc, offset, lang
        self.clusters = clusters
        self.reader = reader
        self.names = defaultdict(set)
        self.entities = {}
        self.nominal_spans = {}
        self.anchors = {}
        self.events = {}
        self.roles = defaultdict(dict)
        self.ambiguous = {}
        self.projected = []
        self.blocked_roles = defaultdict(set)
        self.role_evidence = defaultdict(dict)
        self.coordinated = {}

    def span(self, token):
        if hasattr(token, "start_char"):
            start, end = token.start_char, token.end_char
        else:
            start, end = token.idx, token.idx + len(token.text)
        return self.b.span(self.offset + start, self.offset + end, self.lang)

    def remember(self, key, name):
        self.names[name.casefold()].add(key)

    def entity(self, t):
        if t is None:
            return None
        if t.i in self.entities:
            return self.entities[t.i]
        p = self.nominal_spans.get(t.i) or phrase(t)
        span = self.span(p)
        speaker = self.reader.passage.route.get("turn_speaker")
        if (
            speaker
            and speaker in self.b.nodes
            and t.lower_ in {"i", "me", "yo", "mí", "ich", "mich", "mir", "je", "moi"}
        ):
            from .quotation import boundaries

            if not any(a <= t.idx < z for a, z in boundaries(self.doc.text)):
                self.entities[t.i] = speaker
                return speaker
        name = p.text
        key = None
        ambiguous = t.i in self.ambiguous
        pronoun = (
            t.pos_ == "PRON"
            and not (
                self.lang == "fr"
                and t.text.istitle()
                and (t.ent_type_ == "PER" or t.dep_ == "amod")
            )
        ) or t.lower_ in {"she", "he", "it", "lo", "l’", "l'"}
        determiner = child(t, "det")
        definite = determiner is not None and determiner.lower_ in {
            "the",
            "this",
            "that",
            "le",
            "la",
            "el",
        }
        candidates = self.names[name.casefold()]
        if not candidates and definite and len(p) == 1:
            candidates = self.names[t.lemma_.casefold()]
        if (
            not ambiguous
            and (definite or t.pos_ == "PROPN")
            and len(candidates) == 1
            and not (
                determiner is not None and determiner.lower_ in {"another", "other"}
            )
        ):
            key = next(iter(candidates))
        antecedents = []
        if key is None and not ambiguous and (pronoun or (definite and len(p) == 1)):
            prior = {
                self.anchors[(a, z)]
                for cluster in self.clusters
                if any(a <= t.idx < z for a, z in cluster)
                for a, z in cluster
                if z <= t.idx and (a, z) in self.anchors
            }
            if len(prior) == 1:
                key = prior.pop()
                antecedents = [
                    self.b.span(self.offset + a, self.offset + z, self.lang)
                    for cluster in self.clusters
                    if any(a <= t.idx < z for a, z in cluster)
                    for a, z in cluster
                    if z <= t.idx and self.anchors.get((a, z)) == key
                ]
            elif prior:
                self.ambiguous[t.i] = sorted(prior)
        if key is None and pronoun:
            self.b.graph.unresolved.append(
                {
                    "kind": "reference",
                    "evidence": [span],
                    "candidates": sorted(k for k in self.ambiguous.get(t.i, []) if k),
                }
            )
            self.entities[t.i] = None
            return None
        concept = WEEKDAYS.get(t.lower_) or CONCEPTS.get(t.lemma_.lower())
        if key is None:
            kind = "value" if concept in WEEKDAYS.values() or t.like_num else "entity"
            key = self.b.node(
                kind,
                span,
                concept
                or {
                    "PERSON": "PERSON",
                    "ORG": "ORGANIZATION",
                    "GPE": "PLACE",
                    "LOC": "PLACE",
                    "WORK_OF_ART": "WORK",
                    "DATE": "TIME",
                }.get(t.ent_type_),
            )
        rec = self.b.nodes[key]
        if (
            len(candidates) > 1
            and key not in candidates
            and (definite or t.pos_ == "PROPN")
        ):
            self.b.graph.unresolved.append(
                {
                    "kind": "identity",
                    "mention": key,
                    "evidence": [span],
                    "candidates": sorted(candidates),
                }
            )
        if antecedents:
            self.b.spans[span]["identity_link"] = {
                "entity": key,
                "method": "fastcoref",
                "antecedents": sorted(set(antecedents)),
            }
        if span not in rec["evidence"]:
            rec["evidence"].append(span)
        self.entities[t.i] = key
        self.anchors[(p.start_char, p.end_char)] = key
        for cluster in self.clusters:
            for a, z in cluster:
                if a <= t.idx < z:
                    mention = self.doc.char_span(a, z)
                    if mention is not None and mention.root == t:
                        self.anchors[(a, z)] = key
        if not pronoun:
            self.remember(key, name)
            self.remember(key, t.lemma_)
        for c in t.children:
            if c.dep_ == "amod" and c.pos_ == "ADJ":
                ev = self.span(c)
                value = self.b.node("value", ev, c.lemma_.upper())
                self.b.edge(key, "HAS_PROPERTY", value, [span, ev])
        return key

    def alias(self, original, title):
        key = self.entity(original)
        if key and title is not None:
            p = phrase(title)
            self.entities[title.i] = key
            self.anchors[(p.start_char, p.end_char)] = key
            self.remember(key, p.text)
            self.b.nodes[key]["label"] = p.text
            self.b.nodes[key]["evidence"].append(self.span(p))

    def role(self, event, role, token, key=None, **provenance):
        if token is None:
            return
        if token.is_punct or token.pos_ in {"PUNCT", "SCONJ"}:
            self.blocked_roles[event].add(role)
            self.b.graph.unresolved.append(
                {
                    "kind": "role",
                    "event": event,
                    "role": role,
                    "evidence": [self.span(token)],
                }
            )
            return
        if (
            "Rel" in token.morph.get("PronType")
            and token.head.dep_ in {"relcl", "acl:relcl"}
            and token.head.head.pos_ in {"NOUN", "PROPN"}
        ):
            token = token.head.head
        if "Rel" not in token.morph.get("PronType") and (
            "Int" in token.morph.get("PronType")
            or token.lower_
            in {
                "who",
                "whom",
                "what",
                "qui",
                "quién",
            }
        ):
            self.blocked_roles[event].add(role)
            self.b.graph.unresolved.append(
                {
                    "kind": "open_role",
                    "event": event,
                    "role": role,
                    "evidence": [self.span(token)],
                }
            )
            return
        target = key or self.entity(token)
        ev = self.span(self.nominal_spans.get(token.i) or phrase(token))
        if key is not None and self.b.nodes[key]["kind"] == "value":
            ev = self.b.nodes[key]["evidence"][0]
        if target is None and role == "BELIEVER" and token.pos_ == "PRON":
            target = self.b.node("entity", ev, reference_status="unresolved")
        if target is None:
            self.b.graph.unresolved.append(
                {"kind": "role", "event": event, "role": role, "evidence": [ev]}
            )
            return
        self.roles[event][role] = target
        self.role_evidence[event][role] = ev
        self.b.edge(
            event, role, target, [self.b.nodes[event]["evidence"][0], ev], **provenance
        )

    def event(self, verb, sense, group=""):
        anchor = self.span(verb)
        scope = {"polarity": "positive", "modality": "asserted"}
        if any(
            c.dep_ == "neg" or c.lower_ in {"pas", "no", "never"} for c in verb.children
        ):
            scope["polarity"] = "negative"
        if any(
            c.lower_ in {"would", "will", "may", "might", "could"}
            for c in verb.children
        ):
            scope["modality"] = "prospective"
        event = self.b.node(
            "event", anchor, sense, suffix=group, scope=scope, lemma=verb.lemma_
        )
        for cue in verb.children:
            if cue.dep_ == "neg" or cue.lower_ in {
                "pas",
                "no",
                "never",
                "would",
                "will",
                "may",
                "might",
                "could",
            }:
                self.b.nodes[event]["evidence"].append(self.span(cue))
        if group:
            self.coordinated[event] = self.events[verb.i]
        self.events.setdefault(verb.i, event)
        self.projected.append(event)
        if sense is None:
            self.b.graph.unresolved.append(
                {"kind": "predicate", "event": event, "evidence": [anchor]}
            )
        return event

    def qualifiers(self, event, verb):
        for marker, obj in preps(verb):
            if marker in {
                "on",
                "at",
                "in",
                "during",
                "before",
                "after",
                "until",
                "since",
                "from",
                "pendant",
                "durante",
                "en",
                "à",
            } and (
                obj.lower_ in WEEKDAYS
                or obj.ent_type_ in {"DATE", "TIME"}
                or obj.lower_ == "noon"
            ):
                self.role(event, "TIME", obj)
            elif (
                marker in {"at", "in", "beside", "under", "into"}
                and obj.lemma_ not in {"title", "depth"}
                and not (verb.lemma_ == "translate" and marker == "into")
            ):
                self.role(event, "LOCATION", obj)
            elif self.b.nodes[event]["canonical_id"] is None:
                self.role(event, "OBLIQUE", obj, preposition=marker)
        for c in verb.children:
            if c.lower_ in WEEKDAYS:
                self.role(event, "TIME", c)

    def bind(self, verb, syntax, splits=()):
        lemma = verb.lemma_.lower()
        subj = child(verb, "nsubj", "nsubjpass", "nsubj:pass")
        if (
            self.lang == "fr"
            and subj is not None
            and subj.lower_ == "est"
            and child(subj, "fixed") is not None
        ):
            subjects = [c for c in verb.children if c.dep_ == "nsubj" and c != subj]
            subj = subjects[0] if len(subjects) == 1 else None
        if syntax.french_ask(syntax.words[verb.i + 1]):
            subj = child(verb, "det")
        elif subj is not None and syntax.french_ask(syntax.words[subj.i + 1]):
            subj = next(
                (c for c in verb.children if c.dep_ == "nsubj" and c != subj), None
            )
        passive = (
            (subj is not None and subj.dep_ in PASSIVE_SUBJECT)
            or child(verb, "auxpass", "aux:pass") is not None
            or "Pass" in verb.morph.get("Voice")
        )
        if subj is None:
            subj = controller(verb, syntax.speech(syntax.words[verb.i + 1]))
            if (
                verb.dep_ == "conj"
                and subj is not None
                and subj.dep_ in PASSIVE_SUBJECT
            ):
                passive = True
        objs = [c for c in verb.children if c.dep_ in {"dobj", "obj", "attr", "acomp"}]
        obj = next(
            (
                c
                for c in objs
                if c.pos_ not in {"PRON", "SCONJ"} and not child(c, "case")
            ),
            next(iter(objs), None),
        )

        for report, person, ask, _ in splits:
            if verb == report and obj == person:
                obj = None
            elif verb == ask:
                subj = person
                self.nominal_spans[person.i] = self.doc[person.i : person.i + 1]
        sense, srole, orole = FRAMES.get(
            lemma, frame_for(self.lang, lemma) or (None, "SUBJECT", "OBJECT")
        )
        if sense in {"BEFORE", "AWARD"} and not contextual_arguments(
            sense, subj, obj, passive
        ):
            sense, srole, orole = None, "SUBJECT", "OBJECT"
        if sense in {"BEFORE", "AWARD"}:
            definition = (
                "the chronology of two events"
                if sense == "BEFORE"
                else "receipt of a prize, award, or title"
            )
            start = verb.idx - verb.sent.start_char
            result = self.reader.classify(
                "frame_reading",
                verb.sent.text,
                {"sense": (start, start + len(verb))},
                ("supported", "other"),
                f"Does this use of the target describe {definition}? Select other for an uncertain or different meaning.",
            )
            if result.get("sense") != "supported":
                sense, srole, orole = None, "SUBJECT", "OBJECT"
        if (
            sense == "SALE"
            and srole == "BUYER"
            and belief_reading(self.lang, obj.lemma_ if obj else None, verb.sent.text)
        ):
            sense, srole, orole = "BELIEVE", "BELIEVER", "CONTENT"
        if sense in DEFINITIONS or sense == "BELIEVE":
            start = verb.idx - verb.sent.start_char
            if word_mention(verb.sent.text, start, start + len(verb)):
                return
        if sense in DEFINITIONS:
            start = verb.idx - verb.sent.start_char
            if not literal(
                self.reader,
                sense,
                verb.sent.text,
                start,
                start + len(verb),
                obj.lemma_ if obj else None,
                offset=verb.sent.start_char,
            ):
                sense, srole, orole = None, "SUBJECT", "OBJECT"

        vocab = VOCAB[self.lang]
        for name, forms in (
            ("REPORT", vocab.report),
            ("DENY", vocab.deny),
            ("ASK", vocab.ask),
        ):
            if syntax.is_form(syntax.words[verb.i + 1], forms) or (
                self.lang == "fr" and verb.lower_ == "demande" and name == "ASK"
            ):
                sense, srole, orole = name, "SPEAKER", "CONTENT"
                break
        appointment = syntax.appointment(syntax.words[verb.i + 1])
        if appointment:
            event = self.event(verb, "JOIN_ORGANIZATION")
            for role, word in appointment.items():
                token = self.doc[word.id - 1]
                if role == "ORGANIZATION":
                    a, z = syntax.nominal_span(word)
                    self.nominal_spans[token.i] = self.doc.char_span(a, z)
                self.role(event, role, token)
            return
        if self.lang == "fr" and sense in {"ASK", "DENY", "REPORT"} and subj is None:
            names = [
                c
                for c in verb.children
                if c.i < verb.i
                and c.dep_ == "amod"
                and (c.ent_type_ == "PER" or c.text.istitle() and c.i + 1 == verb.i)
            ]
            if len(names) == 1:
                subj = names[0]
        to = prep(verb, "to")
        if lemma == "write" and to is not None:
            sense, srole, orole, obj = "WROTE_TO", "SENDER", "ADDRESSEE", to
        if lemma == "be" and obj is not None and obj.lemma_ == "author":
            sense, srole, orole, obj = "AUTHORED", "AUTHOR", "WORK", prep(obj, "of")
        if lemma in {"call", "name"} and verb.dep_ == "acl":
            self.alias(verb.head, child(verb, "oprd", "attr", "dobj"))
            return
        event = self.event(verb, sense)
        if lemma == "tell" and subj is not None and obj is not None:
            for clause in (c for c in verb.children if c.dep_ == "ccomp"):
                ref = child(clause, "nsubj")
                if ref is not None and ref.lower_ in {"she", "he"}:
                    self.ambiguous[ref.i] = [self.entity(subj), self.entity(obj)]
        if passive:
            patient = subj
            subj = next(
                (arg for marker, arg in preps(verb) if marker in {"by", "par", "por"}),
                None,
            )
            if obj is None:
                obj = patient
            elif patient is not None and obj != patient:
                # A retained object in a passive can indicate a ditransitive.
                self.b.graph.unresolved.append(
                    {
                        "kind": "passive_participant",
                        "event": event,
                        "evidence": [self.span(patient)],
                    }
                )
        self.role(event, srole, subj)
        if lemma in {"acheter", "comprar"}:
            obj = next(
                (t for t in verb.sent if t.lower_ in {"lo", "la", "l’", "l'"}), obj
            )
        if lemma == "record" and obj is not None:
            obj = self.reading(event, verb, obj)
        if (
            obj is not None
            and sense in {"REPORT", "DENY", "ASK"}
            and syntax.temporal_complement(syntax.words[obj.i + 1])
        ):
            self.role(event, "TIME", obj)
            self.blocked_roles[event].add(orole)
        else:
            self.role(event, orole, obj)
        if sense == "MEASURE" and obj is not None:
            self.role(event, "SITE", prep(obj, "of"))
        if sense == "FOUND" and obj is not None:
            for marker, place in preps(obj):
                if marker == "in" and place.ent_type_ in {"LOC", "GPE"}:
                    self.role(event, "LOCATION", place)
        self.qualifiers(event, verb)
        if sense in {"LOAN", "GIFT", "SALE"}:
            self.transfer(event, verb, sense, srole, orole, subj, obj, to)
        if lemma == "belong":
            self.role(event, "OWNER", to)
        if lemma == "translate":
            title = prep(verb, "under")
            if title is not None and title.lemma_ == "title":
                work = child(title, "appos")
                if work is not None:
                    self.role(event, "TRANSLATION", work)
                    self.remember(self.entity(work), "translation")
            self.role(event, "LANGUAGE", prep(verb, "into"))
        if lemma == "name":
            author = prep(verb, "as")
            if author is not None and author.lemma_ == "author":
                claim = self.event(author, "AUTHORED")
                self.role(claim, "AUTHOR", obj)
                self.role(claim, "WORK", prep(author, "of"))
                self.attribute(event, claim)
        if lemma == "stop":
            activity = child(verb, "xcomp")
            if activity is not None and activity.lemma_ == "transmit":
                self.b.nodes[event]["canonical_id"] = "STOP_TRANSMITTING"
        for marker, earlier in preps(verb):
            if marker in {"after", "before"}:
                other = self.entity(earlier)
                a, b = (other, event) if marker == "after" else (event, other)
                self.b.edge(
                    a,
                    "BEFORE",
                    b,
                    [self.span(earlier.head), self.span(earlier), self.span(verb)],
                )

    def reading(self, event, verb, obj):
        orole = "VALUE"
        match = re.match(
            r"[-+]?\d+(?:\.\d+)?\s*°\s*([CF])\b",
            self.doc.text[verb.idx + len(verb.text) : verb.sent.end_char].lstrip(),
        )
        if match:
            tail = self.doc.text[verb.idx + len(verb.text) : verb.sent.end_char]
            start = (
                self.offset + verb.idx + len(verb.text) + len(tail) - len(tail.lstrip())
            )
            span = self.b.span(start, start + len(match[0]), self.lang)
            value = self.b.node(
                "value",
                span,
                "TEMPERATURE",
                value=float(match[0].split("°")[0]),
                unit="°" + match[1],
            )
            self.role(event, orole, obj, value)
            obj = None
        depth = prep(verb, "at")
        if depth is not None and depth.lemma_ == "depth":
            unit = prep(depth, "of")
            if unit is not None:
                number = child(unit, "nummod")
                if number is not None and number.text.replace(".", "", 1).isdigit():
                    span = self.span(phrase(unit))
                    value = self.b.node(
                        "value",
                        span,
                        "LENGTH",
                        value=float(number.text),
                        unit=unit.lemma_,
                    )
                    self.role(event, "DEPTH", unit, value)
        return obj

    def transfer(self, event, verb, sense, srole, orole, subj, obj, to):
        lemma = verb.lemma_
        if srole in {"BORROWER", "BUYER"}:
            recipient = prep(verb, "from") or prep(verb, "de")
        else:
            recipient = to or prep(verb, "à") or prep(verb, "a")
            if recipient is None and obj is not None:
                recipient = prep(obj, "to") or attached_recipient(obj)
        dat = child(verb, "dative", "iobj")
        if recipient is None and dat is not None and dat.pos_ != "ADP":
            recipient = dat
        role = {
            "LOAN": "LENDER" if lemma == "borrow" else "BORROWER",
            "GIFT": "RECIPIENT",
            "SALE": "SELLER" if srole == "BUYER" else "BUYER",
        }[sense]
        if (
            obj is not None
            and obj.lemma_ in {"ticket", "flight", "route"}
            and recipient is not None
            and recipient.ent_type_ in {"GPE", "LOC"}
        ):
            self.blocked_roles[event].add(role)
            self.b.edge(
                self.entity(obj),
                "DESTINATION",
                self.entity(recipient),
                [self.span(obj), self.span(phrase(recipient))],
            )
        else:
            self.role(event, role, recipient)
        if obj is not None:
            for part in (*verb.children, *obj.children):
                if (
                    part.dep_ == "conj"
                    and part.pos_ in {"NOUN", "PROPN"}
                    and prep(part, "to") is not None
                ):
                    second = self.event(verb, sense, str(part.idx))
                    self.role(second, srole, subj)
                    self.role(second, orole, part)
                    self.role(second, role, prep(part, "to"))
                    self.qualifiers(second, verb)

    def fill_roles(self, event, verb, bound):
        frame = self.b.nodes[event]["canonical_id"]
        binding = FRAMES.get(verb.lemma_)
        if not binding or binding[0] != frame:
            return
        _, subject, obj = binding
        # Only request participant roles defined for this particular verb sense.
        expected = {subject, obj}
        for left, _, right in PROJECTIONS.get(frame, ()):
            expected.update((left, right))
        options = {
            role: [] for role in sorted(expected - bound - self.blocked_roles[event])
        }
        if not options:
            return

        def candidate(role, token):
            if role in options and token.pos_ in {"NOUN", "PROPN", "PRON"}:
                span = phrase(token)
                options[role].append((span.start_char, span.end_char, token))

        for token in verb.children:
            if token.dep_ in {"nsubjpass", "nsubj:pass"}:
                candidate(obj, token)
            elif token.dep_ == "nsubj":
                candidate(subject, token)
            elif token.dep_ in {"obj", "dobj"}:
                candidate(obj, token)
        source_role = {"SALE": "SELLER", "LOAN": "LENDER", "GIFT": "GIVER"}.get(frame)
        dest_role = {"SALE": "BUYER", "LOAN": "BORROWER", "GIFT": "RECIPIENT"}.get(
            frame
        )
        attachments = list(preps(verb))
        goods = child(verb, "obj", "dobj")
        if verb.lemma_ == "buy" and goods is not None:
            # The purchase source can modify its goods ("a map off Jo").
            attachments.extend(
                (marker, token) for marker, token in preps(goods) if marker == "off"
            )
        for marker, token in attachments:
            if marker == "by" and any(
                t.dep_ in {"nsubjpass", "nsubj:pass"} for t in verb.children
            ):
                candidate(subject, token)
            elif (
                marker in {"from", "off", "auprès"}
                and subject != source_role
                and (
                    marker != "off"
                    or token.pos_ == "PROPN"
                    and token.ent_type_ not in {"LOC", "GPE"}
                )
            ):
                candidate(source_role, token)
            elif marker in {"to", "à", "a"} and subject == source_role:
                candidate(dest_role, token)
        sent = verb.sent
        # A second event with the same trigger spelling is ambiguous in this prompt.
        if sum(t.text == verb.text for t in sent) != 1:
            return
        scope = self.b.nodes[event]["scope"]
        scoped = not (
            scope["modality"] == "asserted"
            and (
                any(mark in sent.text for mark in ("?", "？", "؟"))
                or verb.dep_ in {"ccomp", "advcl"}
                and not scope.get("reported_by")
            )
        )
        accepted = self.reader.fill(
            event, frame, verb.text, sent.text, sent.start_char, options, scoped=scoped
        )
        for role, token in accepted.items():
            self.role(event, role, token, reader="nuextract")
            if role in self.roles[event]:
                self.reader.stage["accepted"] += 1

    def attribute(self, parent, nested):
        role = self.roles[parent]
        speaker = role.get("SPEAKER") or role.get("SOURCE")
        self.b.nodes[nested]["scope"].update(attributed_to=speaker, reported_by=parent)
        self.b.edge(
            parent,
            "CONTENT",
            nested,
            self.b.nodes[parent]["evidence"] + self.b.nodes[nested]["evidence"],
        )

    def split_inquiries(self):
        """Recover a French indirect question split at its unpunctuated si marker."""
        if self.lang != "fr":
            return []
        result = []
        for left, right in pairwise(self.doc.sents):
            ask, marker = left[-1], right[0]
            if ask.lower_ != "demande" or ask.dep_ != "punct" or marker.lower_ != "si":
                continue
            report, action = ask.head, marker.head
            if (
                report.lemma_ not in VOCAB["fr"].report.split()
                or marker.dep_ != "mark"
                or action != right.root
                or child(action, "nsubj") is None
                or ask.i < 2
            ):
                continue
            person, complement = self.doc[ask.i - 1], self.doc[ask.i - 2]
            if (
                person.pos_ == "PROPN"
                and person.head == report
                and complement.lower_ in {"que", "qu’", "qu'"}
                and report.i < complement.i
            ):
                result.append((report, person, ask, action))
        return result

    def run(self):
        first_edge = len(self.b.graph.edges)
        splits = self.split_inquiries()
        for sent in self.doc.sents:
            syntax = ClauseSyntax.from_spacy(sent, self.doc.text, self.lang)
            for v in sent:
                recovery = (
                    self.lang == "fr"
                    and v.pos_ == "NOUN"
                    and (
                        syntax.french_ask(syntax.words[v.i + 1])
                        or v.text.endswith(("é", "ée", "és", "ées"))
                        and any(
                            c.dep_.startswith("aux") and c.lemma_ == "avoir"
                            for c in v.children
                        )
                    )
                )
                if (
                    recovery
                    or v.pos_ == "VERB"
                    or (v.pos_ == "AUX" and v.dep_ in {"ROOT", "xcomp", "ccomp", "cop"})
                ):
                    self.bind(v, syntax, splits)
        for i, event in self.events.items():
            v = self.doc[i]
            parent = self.events.get(v.head.i)
            if parent and parent != event:
                scope = self.b.nodes[event]["scope"]
                ev = [self.span(v.head), self.span(v)]
                if v.dep_ == "xcomp" and v.head.lemma_ == "offer":
                    scope["modality"] = "prospective"
                    self.b.edge(parent, "CONTENT", event, ev)
                elif v.head.lemma_ == "cause" and v.dep_ in {"ccomp", "xcomp"}:
                    self.role(parent, "EFFECT", v, event)
        for sent in self.doc.sents:
            syntax = ClauseSyntax.from_spacy(sent, self.doc.text, self.lang)
            events = {t.i + 1: self.events[t.i] for t in sent if t.i in self.events}
            syntax.resolve(
                self.b,
                events,
                sent.text,
                {e: self.roles[e].get("SPEAKER") for e in events.values()},
                self.offset,
            )
        for report, _, ask, action in splits:
            for parent, nested in ((report, ask), (ask, action)):
                if parent.i in self.events and nested.i in self.events:
                    outside = self.events[parent.i]
                    qualify_content(
                        self.b,
                        outside,
                        self.events[nested.i],
                        self.roles[outside].get("SPEAKER"),
                    )
        # Nested content can already be bound directly to another event.
        bound = defaultdict(set)
        for edge in self.b.graph.edges[first_edge:]:
            bound[edge["source"]].add(edge["predicate"])
        for index, event in self.events.items():
            if event not in self.coordinated.values():
                self.fill_roles(event, self.doc[index], bound[event])
        for group, first in self.coordinated.items():
            self.b.nodes[group]["scope"].update(self.b.nodes[first]["scope"])
        for event in self.projected:
            node = self.b.nodes[event]
            roles = self.roles[event]
            if node["scope"]["modality"] == "unknown":
                continue
            for a, p, b in PROJECTIONS.get(node["canonical_id"], []):
                if a in roles and b in roles:
                    support = [
                        *node["evidence"],
                        self.role_evidence[event][a],
                        self.role_evidence[event][b],
                    ]
                    self.b.edge(
                        roles[a],
                        p,
                        roles[b],
                        support,
                        source_event=event,
                        rule=f"{a}.{b}",
                        scope=node["scope"].copy(),
                    )
        for chunk in self.doc.noun_chunks:
            self.entity(chunk.root)
