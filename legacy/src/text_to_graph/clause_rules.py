"""Source-aligned clause relations shared by the spaCy and native interpreters."""

import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Vocabulary:
    report: str
    deny: str
    ask: str
    join: str
    organization: str
    position: str
    complement: str
    negative: str


# Entries are lemmas, with surface forms for parsers with incomplete lemmatization.
VOCAB = {
    "en": Vocabulary(
        report="say report state",
        deny="deny",
        ask="ask inquire",
        join="join",
        organization="",
        position="as",
        complement="that whether if",
        negative="not never n't",
    ),
    "fr": Vocabulary(
        report="dire déclarer affirmer",
        deny="nier démentir",
        ask="demander",
        join="rejoindre intégrer",
        organization="",
        position="comme en_tant_que",
        complement="que qu’ si",
        negative="pas jamais",
    ),
    "es": Vocabulary(
        report="decir afirmar declarar",
        deny="negar desmentir",
        ask="preguntar",
        join="incorporar incorporarse unirse afiliarse",
        organization="a al",
        position="como",
        complement="que si",
        negative="no nunca",
    ),
    "de": Vocabulary(
        report="sagen berichten erklären",
        deny="bestreiten leugnen",
        ask="fragen",
        join="beitreten",
        organization="",
        position="als",
        complement="dass ob",
        negative="nicht nie kein",
    ),
    "ar": Vocabulary(
        report="قال يقول صرح",
        deny="نفى ينفي تنفي أنكر",
        ask="سأل يسأل تسأل",
        join="انضم إنضم",
        organization="إلى الى",
        position="بصفة بصفته بصفتها بصفتي",
        complement="إن أن هل إذا",
        negative="لم لن لا ما ليس",
    ),
    "da": Vocabulary(
        report="sige fortælle",
        deny="benægte afvise",
        ask="spørge",
        join="tiltræde indtræde",
        organization="i",
        position="som",
        complement="at om",
        negative="ikke aldrig",
    ),
    "id": Vocabulary(
        report="berkata mengatakan menyatakan",
        deny="menyangkal membantah",
        ask="bertanya menanyakan",
        join="bergabung",
        organization="dengan di dalam",
        position="sebagai",
        complement="bahwa apakah",
        negative="tidak bukan",
    ),
    "it": Vocabulary(
        report="dire dichiarare affermare annunciare sostenere",
        deny="negare smentire",
        ask="chiedere domandare",
        join="aderire entrare",
        organization="a in",
        position="come",
        complement="che se",
        negative="non mai",
    ),
    "ms": Vocabulary(
        report="berkata mengatakan menyatakan",
        deny="menafikan menyangkal",
        ask="bertanya menanyakan",
        join="menyertai bergabung",
        organization="dengan dalam",
        position="sebagai",
        complement="bahawa sama ada adakah",
        negative="tidak bukan",
    ),
    "pt": Vocabulary(
        report="dizer afirmar declarar",
        deny="negar desmentir",
        ask="perguntar",
        join="ingressar integrar",
        organization="em na no",
        position="como",
        complement="que se",
        negative="não nunca",
    ),
    "ru": Vocabulary(
        report="говорить сказать сообщать",
        deny="отрицать опровергать",
        ask="спрашивать спросить",
        join="вступить вступать присоединиться",
        organization="в к",
        position="в_качестве",
        complement="что ли",
        negative="не никогда",
    ),
}
EMPTY = Vocabulary("", "", "", "", "", "", "", "")
SPEECH = {"REPORT", "DENY", "ASK"}


def key(text, lang):
    text = text.casefold()
    if lang == "ar":
        return re.sub(r"[\u0640\u064b-\u065f\u0670]", "", text)
    return text


@lru_cache(maxsize=512)
def forms_for(choices, lang):
    return frozenset(key(form, lang) for form in choices.split())


def direct_question(text):
    return text.rstrip().rstrip('”»’"」』').rstrip().endswith(("?", "？", "؟"))


def qualify_content(builder, parent, nested, speaker):
    outer = builder.nodes[parent]
    kind = outer["canonical_id"]
    scope = builder.nodes[nested]["scope"]
    outer_scope = outer["scope"]
    scope["reported_by"] = parent
    if outer_scope["polarity"] == "positive" and speaker is not None:
        scope["attributed_to"] = speaker
    else:
        scope.pop("attributed_to", None)
    if outer_scope["polarity"] != "positive":
        scope["modality"] = "unknown"
    elif outer_scope["modality"] in {"denied", "questioned", "unknown"}:
        scope["modality"] = outer_scope["modality"]
    elif kind in {"DENY", "ASK"}:
        scope["modality"] = "denied" if kind == "DENY" else "questioned"
    elif speaker is None:
        scope["modality"] = "unknown"
    if outer_scope.get("condition") or outer_scope["modality"] in {
        "hypothetical",
        "prospective",
        "embedded",
    }:
        scope["governed_by"] = parent
        if scope["modality"] in {"pending", "asserted"}:
            scope["modality"] = "embedded"
    builder.edge(
        parent, "CONTENT", nested, outer["evidence"] + builder.nodes[nested]["evidence"]
    )


class ClauseSyntax:
    """Token IDs and source offsets are in the owning parser's coordinates."""

    def __init__(self, words, source, language, offset=0):
        self.lang = language
        self.vocab = VOCAB.get(language, EMPTY)
        self.words = {w.id: w for w in words}
        self.children = defaultdict(list)
        self.forms = {}
        self.tokens = {}
        for w in words:
            self.children[w.head].append(w)
            surface = key(source[offset + w.start : offset + w.end], language)
            self.tokens[w.id] = surface
            self.forms[w.id] = {surface, key(w.lemma, language)}

    @classmethod
    def from_spacy(cls, sentence, source, lang):
        from .native import Word

        words = [
            Word(
                t.i + 1,
                0 if t.head == t else t.head.i + 1,
                t.dep_.lower(),
                t.pos_,
                t.lemma_,
                t.idx,
                t.idx + len(t),
                str(t.morph),
            )
            for t in sentence
        ]
        return cls(words, source, lang)

    def is_form(self, word, choices):
        return bool(self.forms[word.id].intersection(forms_for(choices, self.lang)))

    def speech(self, word):
        if word.pos not in {"VERB", "X"}:
            return None
        for sense, forms in (
            ("REPORT", self.vocab.report),
            ("DENY", self.vocab.deny),
            ("ASK", self.vocab.ask),
        ):
            if self.is_form(word, forms):
                return sense
        return None

    def content(self, word):
        parent = self.words.get(word.head)
        if not parent or not self.speech(parent) or word.pos not in {"VERB", "X"}:
            return False
        if word.dep == "ccomp":
            return True
        return word.dep in {"obj", "xcomp", "advcl", "advmod", "parataxis"} and any(
            self.is_form(c, self.vocab.complement) for c in self.children[word.id]
        )

    @staticmethod
    def parent_first(links):
        done = set()
        for child in links:
            trail = []
            visiting = set()
            node = child
            while node in links and node not in done and node not in visiting:
                trail.append(node)
                visiting.add(node)
                node = links[node]
            for node in reversed(trail):
                done.add(node)
                yield node

    def speaker(self, verb):
        subjects = [w for w in self.children[verb.id] if w.dep == "nsubj"]
        if len(subjects) != 1:
            return None
        subject = subjects[0]
        if "PronType=Rel" in subject.feats or self.is_form(
            subject, self.vocab.complement
        ):
            parent = self.words.get(verb.head)
            if (
                verb.dep in {"acl:relcl", "relcl"}
                and parent
                and parent.pos in {"NOUN", "PROPN"}
            ):
                return parent
            return None
        if subject.pos in {"PUNCT", "SCONJ", "PART", "DET"} or not any(
            char.isalnum() for char in self.tokens[subject.id]
        ):
            return None
        return subject

    def temporal_complement(self, word):
        weekdays = {
            "it": "lunedì martedì mercoledì giovedì venerdì sabato domenica",
            "en": "monday tuesday wednesday thursday friday saturday sunday",
            "es": "lunes martes miércoles jueves viernes sábado domingo",
            "fr": "lundi mardi mercredi jeudi vendredi samedi dimanche",
        }
        parent = self.words.get(word.head)
        if (
            not parent
            or not self.speech(parent)
            or not self.is_form(word, weekdays.get(self.lang, ""))
        ):
            return False
        return any(
            c.pos == "VERB"
            and (
                c.dep == "ccomp"
                or any(
                    self.is_form(m, self.vocab.complement) and m.dep == "mark"
                    for m in self.children[c.id]
                )
            )
            for c in (*self.children[word.id], *self.children[parent.id])
        )

    def nominal_span(self, word):
        modifiers = [
            c
            for c in self.children[word.id]
            if c.dep.split(":")[0] in {"flat", "compound", "amod", "nummod"}
        ]
        words = [word, *modifiers]
        return min(w.start for w in words), max(w.end for w in words)

    def arguments(self, word):
        """Yield each nominal argument and the words that introduce it."""
        for arg in self.children[word.id]:
            if arg.dep in {"prep", "agent"}:
                for n in self.children[arg.id]:
                    if n.dep == "pobj":
                        yield n, [arg]
            elif arg.pos in {"NOUN", "PROPN", "X", "PRON", "ADJ"}:
                yield (
                    arg,
                    [m for m in self.children[arg.id] if m.dep in {"case", "mark"}],
                )

    def has_marker(self, markers, forms):
        for m in markers:
            if self.is_form(m, forms):
                return True
            fixed = sorted(
                (c for c in self.children[m.id] if c.dep == "fixed"),
                key=lambda c: c.start,
            )
            phrase = "_".join(self.tokens[c.id] for c in [m, *fixed])
            if phrase in forms.split():
                return True
        return False

    def appointment(self, word):
        """Return role heads, an empty mapping for competing heads, or None for no match."""
        separable = (
            self.lang == "de"
            and self.is_form(word, "treten")
            and any(
                c.dep == "compound:prt" and self.is_form(c, "bei")
                for c in self.children[word.id]
            )
        )
        if not (self.is_form(word, self.vocab.join) or separable) or word.pos not in {
            "VERB",
            "X",
        }:
            return None
        organizations, positions, members = [], [], []
        for arg, markers in self.arguments(word):
            if arg.dep == "nsubj":
                members.append(arg)
            elif self.has_marker(markers, self.vocab.position):
                if self.lang == "ar" and any(m.start == arg.start for m in markers):
                    positions.extend(
                        c
                        for c in self.children[word.id]
                        if c.dep == "advcl:pred" and c.pos in {"NOUN", "ADJ"}
                    )
                else:
                    positions.append(arg)
            elif arg.dep in {"obj", "dobj", "iobj"} or self.has_marker(
                markers, self.vocab.organization
            ):
                organizations.append(arg)
                for mod, cues in self.arguments(arg):
                    if self.has_marker(cues, self.vocab.position):
                        positions.append(mod)
        groups = (members, organizations, positions)
        if any(len(group) > 1 for group in groups) or any(
            c.dep == "conj"
            for group in groups
            for arg in group
            for c in self.children[arg.id]
        ):
            return {}
        if not all(groups):
            return None
        org = organizations[0]
        # Italian entrare can also describe entry into a physical location.
        if (
            self.lang == "it"
            and self.is_form(word, "entrare")
            and not self.is_form(
                org,
                "organizzazione associazione azienda cooperativa istituto squadra società",
            )
        ):
            return None
        return {"MEMBER": members[0], "ORGANIZATION": org, "POSITION": positions[0]}

    def negatives(self, word):
        return [
            c
            for c in self.children[word.id]
            if c.dep == "neg"
            or self.is_form(c, self.vocab.negative)
            or "Polarity=Neg" in c.feats
        ]

    def interrogative(self, word):
        return "PronType=Int" in word.feats or self.is_form(
            word,
            "who whom whose what qui quién wer wem siapa кто кого кому من hvem chi quem",
        )

    def clause_head(self, w):
        return self.words[w.head] if w.dep == "cop" and w.head in self.words else w

    def nominal_root(self, word):
        # Malay action nominalizations can be tagged X by the local parser.
        return (
            self.lang == "ms"
            and word.pos == "X"
            and not word.head
            and re.fullmatch(r"pe\w{3,}an", self.tokens[word.id]) is not None
            and any(c.dep in {"compound", "nmod"} for c in self.children[word.id])
        )

    def french_ask(self, word):
        parent = self.words.get(word.head)
        return (
            self.lang == "fr"
            and self.is_form(word, "demande")
            and word.pos == "NOUN"
            and parent
            and (
                word.dep == "nsubj"
                and any(
                    c.dep == "det" and c.pos == "PROPN" for c in self.children[word.id]
                )
                and any(
                    c.dep == "mark" and self.is_form(c, "si")
                    for c in self.children[parent.id]
                )
                and any(
                    c.dep == "nsubj" and c.id != word.id
                    for c in self.children[parent.id]
                )
            )
        )

    def links(self, events):
        links = {}
        for index in events:
            w = self.words[index]
            head = self.clause_head(w)
            parent = head.head
            if (
                self.lang == "ms"
                and parent in self.words
                and self.is_form(self.words[parent], "ada")
                and any(self.is_form(c, "sama") for c in self.children[parent])
            ):
                parent = self.words[parent].head
            if parent not in events or parent == index:
                continue
            particle_question = (
                self.lang == "ru"
                and head.dep == "conj"
                and self.speech(self.words[parent]) == "ASK"
                and any(self.is_form(c, "ли") for c in self.children[index])
            )
            if head.dep == "ccomp" or self.content(w) or particle_question:
                links[index] = parent
        for index in events:
            w = self.words[index]
            if self.french_ask(w) and w.head in events:
                links[w.head] = index
        for index in events:
            w = self.words[index]
            if (
                w.dep == "conj"
                and w.head in links
                and (
                    not any(
                        c.dep.split(":")[0] in {"nsubj", "csubj"}
                        for c in self.children[index]
                    )
                    or self.lang == "ru"
                    and self.speech(self.words[links[w.head]]) == "ASK"
                    and any(self.is_form(c, "ли") for c in self.children[index])
                )
            ):
                links[index] = links[w.head]
        return links

    def progressive_helper(self, word):
        return (
            self.lang == "it"
            and self.is_form(word, "stare")
            and word.dep == "xcomp"
            and any(
                c.pos == "VERB" and "VerbForm=Ger" in c.feats
                for c in self.children[word.id]
            )
        )

    def italian_links(self, events, links, sentence):
        for index in events:
            word = self.words[index]
            parent = self.words.get(word.head)
            if (
                parent
                and parent.head in events
                and parent.dep == "xcomp"
                and self.is_form(parent, "stare")
                and "VerbForm=Ger" in word.feats
            ):
                links[index] = parent.head
            if (
                parent
                and parent.id in events
                and self.is_form(parent, "essere")
                and parent.dep == "ccomp"
                and word.dep == "advcl"
                and "VerbForm=Inf" in word.feats
                and any(
                    self.is_form(c, "a") and c.dep == "mark"
                    for c in self.children[index]
                )
            ):
                links[index] = parent.id
            if not self.speech(word):
                continue
            if word.dep == "parataxis" and word.head in events and word.head < index:
                links[word.head] = index
            # UDPipe sometimes attaches the trailing attribution inside a purpose
            # clause. The closing quote immediately before the reporting auxiliary
            # bounds its content independently of that attachment.
            prefix = sentence[: word.start - min(w.start for w in self.words.values())]
            closing = re.search(
                r'["”»]\s*(?:,\s*)?(?:ha|hanno|aveva|avevano)\s*$', prefix
            )
            if closing:
                quoted = [
                    self.words[k]
                    for k in events
                    if k < index
                    and ("Mood=Ind" in self.words[k].feats or self.words[k].head == 0)
                ]
                finite = [w for w in quoted if "Mood=Ind" in w.feats]
                heads = (
                    finite if len(finite) == 1 else [w for w in quoted if not w.head]
                )
                if len(heads) == 1:
                    links[heads[0].id] = index
            # A time adjunct may intervene between the reporting verb and its
            # finite complement in the dependency tree.
            for adjunct in self.children[index]:
                if self.is_form(
                    adjunct, "lunedì martedì mercoledì giovedì venerdì sabato domenica"
                ):
                    for clause in self.children[adjunct.id]:
                        if clause.id in events and any(
                            self.is_form(c, "che") for c in self.children[clause.id]
                        ):
                            links[clause.id] = index

    def qualify_action(self, builder, word, node, question, offset):
        scope = node["scope"]
        children = self.children[word.id]
        auxiliaries = [c for c in children if c.dep.split(":")[0] in {"aux", "md"}]
        imperative = "Mood=Imp" in word.feats or (
            self.lang == "en"
            and word.dep.lower() == "root"
            and word.pos == "VERB"
            and "VerbForm=Inf" in word.feats
            and not auxiliaries
            and not any(c.dep.startswith(("nsubj", "csubj")) for c in children)
        )
        if question:
            scope["speech_act"] = "question"
        elif imperative:
            scope.update(speech_act="directive", modality="prospective")
        meanings = {
            "en": {
                "might": "possibility",
                "may": "ambiguous",
                "must": "obligation",
                "will": "future",
            },
            "de": {
                "könnte": "possibility",
                "müssen": "obligation",
                "dürfen": "permission",
                "werden": "future",
            },
            "es": {"deber": "obligation", "poder": "ambiguous"},
        }.get(self.lang, {})
        for cue in auxiliaries:
            meaning = meanings.get(
                self.tokens[cue.id], meanings.get(key(cue.lemma, self.lang))
            )
            if not meaning:
                continue
            if meaning == "obligation" and (
                word.lemma in {"be", "have", "sein", "ser", "estar"}
                or any(c.lemma in {"have", "haber"} for c in auxiliaries)
            ):
                meaning = "ambiguous"
            if meaning == "future":
                scope["time_reference"] = "future"
            else:
                scope["modal_force"] = meaning
            if scope["modality"] == "asserted":
                scope["modality"] = "prospective"
            span = builder.span(offset + cue.start, offset + cue.end, self.lang)
            if span not in node["evidence"]:
                node["evidence"].append(span)

    def resolve(self, builder, events, sentence, speakers, offset=0):
        links = self.links(events)
        if self.lang == "it":
            self.italian_links(events, links, sentence)
        governors = links.copy()
        for index, event in events.items():
            word = self.words[index]
            node = builder.nodes[event]
            scope = node["scope"]
            head = self.clause_head(word)
            parent_word = self.words.get(head.head)
            question_root = not head.head or (
                parent_word and not parent_word.head and self.interrogative(parent_word)
            )
            for vocative in self.children[head.id]:
                leading_address = (
                    scope.get("speech_act") == "directive"
                    and vocative.pos == "PROPN"
                    and vocative.dep == "npadvmod"
                    and vocative.end <= word.start
                    and builder.text[
                        offset + vocative.end : offset + word.start
                    ].strip()
                    == ","
                )
                if vocative.dep == "vocative" or leading_address:
                    a, z = self.nominal_span(vocative)
                    span = builder.span(offset + a, offset + z, self.lang)
                    scope["addressee"] = builder.node("entity", span)
            if (
                head.dep.split(":")[0] == "advcl"
                and head.head in events
                and index not in links
            ):
                cue = next(
                    (
                        c
                        for c in self.children[head.id]
                        if c.dep == "mark"
                        and self.is_form(
                            c,
                            "if unless si wenn falls hvis إن إذا jika kalau apabila se caso если",
                        )
                    ),
                    None,
                )
                if cue:
                    parent = events[head.head]
                    support = builder.span(
                        offset + cue.start, offset + cue.end, self.lang
                    )
                    builder.nodes[parent]["scope"]["condition"] = event
                    builder.nodes[parent]["scope"]["condition_type"] = (
                        "exception" if self.is_form(cue, "unless") else "condition"
                    )
                    if support not in builder.nodes[parent]["evidence"]:
                        builder.nodes[parent]["evidence"].append(support)
                    scope["modality"] = "hypothetical"
                    builder.edge(
                        parent,
                        "CONDITION",
                        event,
                        [
                            builder.nodes[parent]["evidence"][0],
                            support,
                            node["evidence"][0],
                        ],
                    )
            self.qualify_action(
                builder, word, node, question_root and direct_question(sentence), offset
            )
            if question_root and direct_question(sentence):
                scope["modality"] = "questioned"
            if (
                index not in links
                and word.head
                and word.dep.split(":")[0]
                in {"ccomp", "xcomp", "acl", "advcl", "parataxis"}
            ) and scope["modality"] == "asserted":
                scope["modality"] = "embedded"
            if (
                head.head in events
                and index not in links
                and (
                    head.dep == "xcomp"
                    or (
                        head.dep == "conj"
                        and not any(
                            c.dep.split(":")[0] in {"nsubj", "csubj"}
                            for c in self.children[index]
                        )
                    )
                )
            ):
                governors[index] = head.head
            if (
                index not in links
                and head.dep == "xcomp"
                and head.head in events
                and builder.nodes[events[head.head]]["canonical_id"]
                not in {"CAUSE", "OFFER"}
            ):
                parent = events[head.head]
                builder.edge(
                    parent,
                    "ACTIVITY",
                    event,
                    builder.nodes[parent]["evidence"] + node["evidence"],
                )
                scope.setdefault("governed_by", parent)
                if (
                    builder.nodes[parent]["canonical_id"] == "REFUSE"
                    and scope["modality"] == "unknown"
                ):
                    scope["modality"] = "embedded"
        for index in self.parent_first(governors):
            parent = events[governors[index]]
            parent_scope = builder.nodes[parent]["scope"]
            nested_scope = builder.nodes[events[index]]["scope"]
            if index not in links:
                for field in ("attributed_to", "reported_by", "condition"):
                    if field in parent_scope:
                        nested_scope.setdefault(field, parent_scope[field])
                if parent_scope["modality"] in {
                    "questioned",
                    "denied",
                    "hypothetical",
                    "prospective",
                }:
                    nested_scope["modality"] = parent_scope["modality"]
                continue
            child = events[index]
            if builder.nodes[parent]["canonical_id"] in SPEECH:
                qualify_content(builder, parent, child, speakers.get(parent))
            else:
                node = builder.nodes[child]
                builder.edge(
                    parent,
                    "CONTENT",
                    child,
                    builder.nodes[parent]["evidence"] + node["evidence"],
                )
                node["scope"]["governed_by"] = parent
                if any(
                    c.dep in {"mark", "advmod"}
                    and self.is_form(c, "whether si ob om apakah adakah li ли se هل")
                    for c in self.children[index]
                ):
                    node["scope"]["modality"] = "questioned"
                elif node["scope"]["modality"] == "asserted":
                    node["scope"]["modality"] = "embedded"
