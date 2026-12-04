"""Source-aligned syntax from local parsers and qualified native loan constructions."""

import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from .catalog import ROUTES, asset_path
from .clause_rules import ClauseSyntax
from .transfers import belief_reading, frame_for, literal, word_mention
from .vocabulary import LOAN_ITEMS, PROJECTIONS


@dataclass
class Word:
    id: int
    head: int
    dep: str
    pos: str
    lemma: str
    start: int
    end: int
    feats: str = ""


@dataclass
class Sentence:
    start_char: int
    text: str
    words: list


def sentence(text, words):
    if not words or any(not 0 <= w.start < w.end <= len(text) for w in words):
        raise ValueError("Parser returned unaligned tokens")
    start, end = words[0].start, words[-1].end
    return Sentence(start, text[start:end], words)


def udpipe_reader(path):
    from ufal.udpipe import Model, ProcessingError
    from ufal.udpipe import Sentence as UDSentence

    model = Model.load(str(path))
    if model is None:
        raise OSError(f"Cannot open {path}. Run text-to-graph-setup.")

    def read(text):
        tokenizer = model.newTokenizer("ranges")
        tokenizer.setText(text)
        sent, error = UDSentence(), ProcessingError()
        while tokenizer.nextSentence(sent, error):
            if not model.tag(sent, Model.DEFAULT) or not model.parse(
                sent, Model.DEFAULT
            ):
                raise ValueError("UDPipe failed to parse sentence")
            surface = {
                i: m
                for m in sent.multiwordTokens
                for i in range(m.idFirst, m.idLast + 1)
            }
            words = []
            for w in list(sent.words)[1:]:
                token = surface.get(w.id, w)
                words.append(
                    Word(
                        w.id,
                        w.head,
                        w.deprel,
                        w.upostag,
                        w.lemma,
                        token.getTokenRangeStart(),
                        token.getTokenRangeEnd(),
                        w.feats,
                    )
                )
            yield sentence(text, words)
        if error.occurred():
            raise ValueError(error.message)

    return read


def stanza_pipeline(route):
    from stanza import Pipeline
    from stanza.pipeline.core import DownloadMethod

    options = {}
    if route["model"] == "or":
        from stanza.models.common.foundation_cache import FoundationCache

        cache = FoundationCache(local_files_only=True)
        local = str(asset_path("hf/muril"))
        cache.load_bert(local)
        cache.bert["google/muril-large-cased"] = cache.bert.pop(local)
        options["foundation_cache"] = cache
    # The standalone Turkic checkpoints predate Stanza's removal of the four
    # reserved vocabulary symbols from the relation classifier.
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as temp:
        if route["model"] in {"az", "ba", "tk", "tt"}:
            import torch
            from stanza.models.common.vocab import VOCAB_PREFIX_SIZE

            source = asset_path(f"stanza/{route['model']}/depparse/native.pt")
            checkpoint = torch.load(source, map_location="cpu", weights_only=True)
            state = checkpoint["model"]
            prefix = "deprel.scorer.W_bilin."
            labels = checkpoint["vocab"]["deprel"]["_id2unit"]
            if state[prefix + "bias"].numel() == len(labels):
                state[prefix + "weight"] = state[prefix + "weight"][
                    ..., VOCAB_PREFIX_SIZE:
                ].contiguous()
                state[prefix + "bias"] = state[prefix + "bias"][
                    VOCAB_PREFIX_SIZE:
                ].contiguous()
                converted = Path(temp) / "parser.pt"
                torch.save(checkpoint, converted)
                options["depparse_model_path"] = str(converted)
            del checkpoint, state
        return Pipeline(
            lang=route["model"],
            dir=str(asset_path("stanza")),
            package=None,
            processors=route["processors"],
            use_gpu=False,
            resources_filepath=str(Path(__file__).with_name("stanza_resources.json")),
            download_method=DownloadMethod.NONE,
            verbose=False,
            **options,
        )


def stanza_parser(route):
    nlp = stanza_pipeline(route)

    def convert(text, doc):
        for sent in doc.sentences:
            words = [
                Word(
                    w.id,
                    w.head,
                    w.deprel,
                    w.upos,
                    w.lemma or w.text,
                    w.start_char if w.start_char is not None else t.start_char,
                    w.end_char if w.end_char is not None else t.end_char,
                    w.feats or "",
                )
                for t in sent.tokens
                for w in t.words
            ]
            yield sentence(text, words)

    return NativeParser(
        lambda text: convert(text, nlp(text)),
        route["revision"],
        lambda texts: (
            convert(text, doc)
            for text, doc in zip(texts, nlp.bulk_process(texts), strict=True)
        ),
    )


def spacy_reader(route):
    import spacy
    from spacy.tokens import Doc

    nlp = spacy.load(
        route["model"]
        if route["backend"] == "spacy_package"
        else asset_path(route["model"])
    )
    segment = stanza_pipeline(route["segmenter"]) if "segmenter" in route else None

    def tokenize(text):
        if segment:
            tokens = [t for s in segment(text).sentences for t in s.tokens]
            spans = [(t.start_char, t.end_char) for t in tokens]
            doc = Doc(
                nlp.vocab,
                words=[text[a:z] for a, z in spans],
                spaces=[False] * len(spans),
            )
        else:
            doc, spans = text, None
        return doc, spans

    def convert(text, doc, spans):
        if spans is None:
            spans = [(t.idx, t.idx + len(t)) for t in doc]
        for sent in doc.sents:
            words = [
                Word(
                    t.i + 1,
                    0 if t.head == t else t.head.i + 1,
                    t.dep_.lower(),
                    t.pos_,
                    t.lemma_ or t.text,
                    *spans[t.i],
                    str(t.morph),
                )
                for t in sent
            ]
            yield sentence(text, words)

    def read(text):
        value, spans = tokenize(text)
        return convert(text, nlp(value), spans)

    def bulk(texts):
        values, offsets = zip(*(tokenize(text) for text in texts))
        docs = nlp.pipe(values, batch_size=len(texts))
        return (
            convert(text, doc, spans)
            for text, doc, spans in zip(texts, docs, offsets, strict=True)
        )

    version = route.get("revision")
    if route["backend"] == "spacy_package":
        from importlib.metadata import version as package_version

        version = package_version(route["model"])
    return NativeParser(read, version, bulk)


def cantonese_reader(route):
    from transformers import pipeline

    nlp = pipeline(
        "universal-dependencies",
        model=str(asset_path(route["model"])),
        trust_remote_code=True,
        device=-1,
        aggregation_strategy="simple",
    )

    def read(text):
        for part in re.finditer(r"[^。！？\r\n]{1,120}[。！？]?|[。！？]", text):
            cursor = part.start()
            words = []
            for line in nlp(part[0]).splitlines():
                if not line or line.startswith("#"):
                    continue
                i, form, _lemma, pos, _, feats, head, dep, _, _ = line.split("\t")
                start = text.index(form, cursor, part.end())
                cursor = start + len(form)
                words.append(
                    Word(int(i), int(head), dep, pos, form, start, cursor, feats)
                )
            if words:
                yield sentence(text, words)

    return read


class NativeParser:
    def __init__(self, reader, model, bulk=None):
        self.bulk = bulk
        self.read = reader
        self.meta = {"version": model}

    def __call__(self, text):
        return SimpleNamespace(sents=list(self.read(text)))

    def pipe(self, texts, *, batch_size):
        if self.bulk is None:
            return map(self, texts)
        return (
            SimpleNamespace(sents=list(sentences)) for sentences in self.bulk(texts)
        )


class ChineseParser:
    """Keep both script variants under one language lease."""

    def __init__(self, route):
        self.route = route
        self.readers = {"model": udpipe_reader(asset_path(route["model"]))}
        self.meta = {"version": "UDPipe UD 2.5"}

    def reader(self, variant):
        if variant not in self.readers:
            self.readers[variant] = udpipe_reader(asset_path(self.route[variant]))
        return self.readers[variant]

    def __call__(self, text):
        import hanzidentifier

        variant = (
            "traditional"
            if hanzidentifier.identify(text) == hanzidentifier.TRADITIONAL
            else "model"
        )
        return SimpleNamespace(
            sents=list(self.reader(variant)(text)), parser_name=self.route[variant]
        )


def load_parser(lang):
    route = ROUTES[lang]
    if lang == "zh":
        return ChineseParser(route)
    backend = route["backend"]
    if backend == "stanza":
        return stanza_parser(route)
    if backend in {"spacy", "spacy_package"}:
        return spacy_reader(route)
    if backend == "udpipe":
        reader = udpipe_reader(asset_path(route["model"]))
    elif backend == "camel":
        from .egyptian import reader as egyptian_reader

        reader = egyptian_reader(route)
    elif backend == "amharic":
        from .amharic import reader as amharic_reader

        reader = amharic_reader(route)
    elif backend == "malaya":
        from .malay import reader as malay_reader

        reader = malay_reader(route)
    elif backend == "cantonese":
        reader = cantonese_reader(route)
    else:
        raise ValueError(f"Unknown parser backend {backend}")
    return NativeParser(reader, route["revision"])


# Qualified entries specify the lending predicate, recipient marker, and negation.
LOANS = {
    "ar": ("أعار أعارت تُعِر", "إلى", "لم لا ما"),
    "ms": ("meminjamkan", "kepada", "tidak"),
    "id": ("meminjamkan", "kepada", "tidak"),
    "da": ("låne", "til", "ikke"),
    "ru": ("одолжить", "", "не"),
    "de": ("verleihen", "an", "nicht kein keine keinen keinem"),
    "it": ("prestare presti", "a", "non"),
    "pt": ("emprestar empresta empreste", "a para", "não"),
}
QUALIFIED = set(LOANS)


def question_sentences(doc, text, lang):
    """Recover a verb-initial loan question split or tagged as a noun phrase."""
    if lang not in {"da", "de"} or not text.rstrip().endswith("?"):
        return doc.sents
    words = [w for sent in doc.sents for w in sent.words]
    # Accept a single name, an optionally modified direct object and a
    # marked recipient. Retain the parser analysis when an argument is ambiguous.
    if len(words) < 6:
        return doc.sents
    forms = [text[w.start : w.end] for w in words]
    lemma, finite, adp = (
        ("låne", "låner", "til") if lang == "da" else ("verleihen", "verleiht", "an")
    )
    if (
        forms[0].casefold() != finite
        or words[0].pos == "VERB"
        or forms[-1] != "?"
        or not forms[1].istitle()
        or not forms[-2].istitle()
        or forms[-3].casefold() != adp
    ):
        return doc.sents
    modifiers = words[2:-4]
    item_id = len(words) - 3
    recipient_id = len(words) - 1
    if words[-4].pos != "NOUN" or any(
        w.pos not in {"DET", "ADJ", "NUM"} for w in modifiers
    ):
        return doc.sents
    labels = [("VERB", "root", 0), ("PROPN", "nsubj", 1)]
    dependencies = {"DET": "det", "ADJ": "amod", "NUM": "nummod"}
    labels.extend((w.pos, dependencies[w.pos], item_id) for w in modifiers)
    labels.extend(
        [
            ("NOUN", "obj", 1),
            ("ADP", "case", recipient_id),
            ("PROPN", "obl", 1),
            ("PUNCT", "punct", 1),
        ]
    )
    repaired = [
        replace(w, id=i, head=h, dep=d, pos=pos, lemma=lemma if i == 1 else w.lemma)
        for i, (w, (pos, d, h)) in enumerate(zip(words, labels, strict=True), 1)
    ]
    return [sentence(text, repaired)]


def interpret(b, doc, base, lang, *, source, qualified, reader):
    def evidence(w):
        return b.span(base + w.start, base + w.end, lang)

    for sent in question_sentences(doc, source, lang):
        syntax = ClauseSyntax(sent.words, b.text, lang, base)
        events, speakers = {}, {}
        transfers = []
        for verb in sent.words:
            if syntax.nominal_root(verb) or syntax.progressive_helper(verb):
                continue
            if (
                verb.pos != "VERB"
                and not (verb.pos == "AUX" and verb.dep in {"cop", "xcomp", "ccomp"})
                and not (
                    verb.pos == "X"
                    and (
                        verb.head == 0
                        or syntax.content(verb)
                        or syntax.speech(verb)
                        or (
                            verb.dep in {"ccomp", "xcomp", "conj", "advcl"}
                            and any(
                                c.dep in {"nsubj", "obj"}
                                for c in syntax.children[verb.id]
                            )
                        )
                        or (qualified and frame_for(lang, syntax.tokens[verb.id]))
                        or (qualified and syntax.is_form(verb, LOANS[lang][0]))
                    )
                )
            ):
                continue
            anchor = evidence(verb)
            frame = (
                (frame_for(lang, verb.lemma) or frame_for(lang, syntax.tokens[verb.id]))
                if qualified
                else None
            )
            if qualified and syntax.is_form(verb, LOANS[lang][0]):
                frame = ("LOAN", "LENDER", "ITEM")
            binding = (
                transfer_roles(sent, verb, lang, b.text, base, syntax, frame)
                if frame
                else None
            )
            appointment = syntax.appointment(verb) if qualified else None
            reading = "JOIN_ORGANIZATION" if appointment else None
            arguments = appointment or {}
            if binding:
                start = verb.start - sent.start_char
                if word_mention(sent.text, start, verb.end - sent.start_char):
                    continue
                item = binding[0].get(frame[2])
                belief = frame[1] == "BUYER" and belief_reading(
                    lang,
                    item.lemma if item else None,
                    sent.text,
                    separated=any(
                        w.dep == "compound:prt" and syntax.is_form(w, "ab")
                        for w in syntax.children[verb.id]
                    ),
                )
                if belief is None:
                    binding = None
                elif belief:
                    reading = "BELIEVE"
                    arguments = {
                        new: binding[0][old]
                        for old, new in (("BUYER", "BELIEVER"), ("GOODS", "CONTENT"))
                        if old in binding[0]
                    }
                    binding = None
                elif not literal(
                    reader,
                    frame[0],
                    sent.text,
                    start,
                    verb.end - sent.start_char,
                    item.lemma if item else None,
                    offset=sent.start_char,
                ):
                    binding = None
            speech = syntax.speech(verb) if qualified else None
            if lang == "it" and syntax.is_form(verb, "rifiutare"):
                reading = "REFUSE"
            if reading:
                event = b.node(
                    "event",
                    anchor,
                    reading,
                    lemma=verb.lemma,
                    scope={
                        "polarity": "negative"
                        if syntax.negatives(verb)
                        else "positive",
                        "modality": "asserted",
                    },
                )
                events[verb.id] = event
                for cue in syntax.negatives(verb):
                    b.nodes[event]["evidence"].append(evidence(cue))
                for role, arg in arguments.items():
                    span = evidence(arg)
                    b.edge(event, role, b.node("entity", span), [anchor, span])
                continue
            if binding is None:
                if frame:
                    occurrence = (frame[0], verb.start, verb.end)
                    reader.transfer_readings[occurrence] = False
                event = b.node(
                    "event",
                    anchor,
                    speech,
                    mapping_status="mapped" if speech else "unresolved",
                    lemma=verb.lemma,
                    scope={"polarity": "unknown", "modality": "unknown"},
                )
                events[verb.id] = event
                if speech:
                    neg = syntax.negatives(verb)
                    b.nodes[event]["scope"].update(
                        polarity="negative" if neg else "positive", modality="asserted"
                    )
                    subject = syntax.speaker(verb)
                    if subject:
                        a, z = syntax.nominal_span(subject)
                        span = b.span(base + a, base + z, lang)
                        speakers[event] = b.node("entity", span)
                        b.edge(event, "SPEAKER", speakers[event], [anchor, span])
                    for modifier in syntax.children[verb.id]:
                        if syntax.temporal_complement(modifier):
                            span = evidence(modifier)
                            b.edge(
                                event,
                                "TIME",
                                b.node("value", span, "TIME"),
                                [anchor, span],
                            )
                    continue
                if qualified:
                    subjects = [w for w in syntax.children[verb.id] if w.dep == "nsubj"]
                    objects = [w for w in syntax.children[verb.id] if w.dep == "obj"]
                    for role, words in (("SUBJECT", subjects), ("OBJECT", objects)):
                        if len(words) != 1:
                            continue
                        arg = words[0]
                        if (
                            arg.pos not in {"NOUN", "PROPN", "PRON"}
                            or syntax.interrogative(arg)
                            or any(c.dep == "conj" for c in syntax.children[arg.id])
                        ):
                            continue
                        a, z = syntax.nominal_span(arg)
                        span = b.span(base + a, base + z, lang)
                        target = b.node("entity", span, **({"reference_status":"unresolved"} if arg.pos == "PRON" else {}))
                        b.edge(event, role, target, [anchor, span])
                arguments = [
                    {"dependency": w.dep, "evidence": [evidence(w)]}
                    for w in sent.words
                    if w.head == verb.id
                    and w.dep.split(":")[0] in {"obj", "iobj", "obl", "nsubj", "csubj"}
                ]
                b.graph.unresolved.append(
                    {
                        "kind": "predicate",
                        "event": event,
                        "lemma": verb.lemma,
                        "evidence": [anchor],
                        "arguments": arguments,
                    }
                )
                continue
            roles, neg = binding
            for role, argument in list(roles.items()):
                head = syntax.words.get(verb.head)
                if (
                    head
                    and syntax.interrogative(head)
                    and syntax.is_form(argument, "yang")
                ):
                    roles[role] = head
            scope = {
                "polarity": "negative" if neg else "positive",
                "modality": "asserted",
            }
            if "Mood=Cnd" in verb.feats or any(
                w.dep == "aux" and ("Mood=Cnd" in w.feats or "Tense=Fut" in w.feats)
                for w in syntax.children[verb.id]
            ):
                scope["modality"] = "prospective"
            elif verb.head and (verb.dep == "conj" or verb.dep.startswith("advcl")):
                scope["modality"] = "unknown"
            event = b.node("event", anchor, frame[0], lemma=verb.lemma, scope=scope)
            events[verb.id] = event
            if neg:
                b.nodes[event]["evidence"].append(evidence(neg))
            transfers.append((event, verb, frame, roles, anchor))

        syntax.resolve(b, events, sent.text, speakers, base)
        for event, verb, frame, roles, anchor in transfers:
            scope = b.nodes[event]["scope"]
            other = COUNTERPART[frame[1]]
            missing = {frame[1], other, frame[2]} - roles.keys()
            recovered = {}
            if missing:
                options = {key: [] for key in sorted(missing)}
                markers = transfer_markers(lang, frame)
                nominal_heads = {
                    verb.id,
                    *(w.id for w in roles.values() if w.dep == "obj"),
                }
                for word in sent.words:
                    if word.head not in nominal_heads or word.pos not in {
                        "NOUN",
                        "PROPN",
                        "PRON",
                        "X",
                    }:
                        continue
                    role = None
                    if word.head == verb.id and word.dep == "nsubj":
                        role = frame[1]
                    elif word.head == verb.id and word.dep == "obj":
                        role = frame[2]
                    elif (word.dep == "iobj" and frame[1] != "BUYER") or (
                        word.dep.split(":")[0] in {"obl", "nmod"}
                        and (
                            ("Case=Dat" in word.feats and frame[1] != "BUYER")
                            or any(
                                t.head == word.id
                                and t.dep == "case"
                                and b.text[base + t.start : base + t.end].casefold()
                                in markers
                                for t in sent.words
                            )
                        )
                    ):
                        role = COUNTERPART[frame[1]]
                    if role in options:
                        options[role].append((word.start, word.end, word))
                recovered = reader.fill(
                    event,
                    frame[0],
                    b.spans[anchor]["text"],
                    sent.text,
                    sent.start_char,
                    {role: choices for role, choices in options.items() if choices},
                    scoped=scope["modality"] != "unknown",
                )
                roles.update(recovered)
                reader.stage["accepted"] += len(recovered)
            entities = {}
            for role, w in roles.items():
                span = evidence(w)
                if syntax.interrogative(w):
                    b.graph.unresolved.append(
                        {
                            "kind": "open_role",
                            "event": event,
                            "role": role,
                            "evidence": [span],
                        }
                    )
                    continue
                concept = None
                if role == "ITEM":
                    forms = LOAN_ITEMS[lang]
                    concept = forms.get(w.lemma.casefold()) or forms.get(
                        b.spans[span]["text"].casefold()
                    )
                entities[role] = b.node("entity", span, concept)
                b.edge(
                    event,
                    role,
                    entities[role],
                    [anchor, span],
                    **({"reader": "nuextract"} if role in recovered else {}),
                )
            if scope["modality"] == "unknown":
                continue
            for role, pred, item_role in PROJECTIONS[frame[0]]:
                if role not in entities or item_role not in entities:
                    continue
                b.edge(
                    entities[role],
                    pred,
                    entities[item_role],
                    list(b.nodes[event]["evidence"])
                    + [
                        b.nodes[entities[role]]["evidence"][0],
                        b.nodes[entities[item_role]]["evidence"][0],
                    ],
                    source_event=event,
                    rule=f"{role}.ITEM",
                    scope=scope,
                )


COUNTERPART = {
    "LENDER": "BORROWER",
    "SELLER": "BUYER",
    "BUYER": "SELLER",
    "GIVER": "RECIPIENT",
}
SOURCE_MARKERS = {
    "ar": "من",
    "de": "von bei",
    "da": "af fra",
    "ms": "daripada",
    "id": "dari",
    "it": "da",
    "pt": "de",
    "ru": "у",
}


def transfer_markers(lang, frame):
    return (SOURCE_MARKERS[lang] if frame[1] == "BUYER" else LOANS[lang][1]).split()


def transfer_roles(sent, verb, lang, text, base, syntax, frame):
    if lang not in LOANS:
        return
    markers = transfer_markers(lang, frame)
    negatives = LOANS[lang][2].split()

    def form(w):
        return text[base + w.start : base + w.end].casefold()

    children = [w for w in sent.words if w.head == verb.id]
    nominals = {"PROPN", "NOUN", "X"} if lang in {"ar", "ms"} else {"PROPN", "NOUN"}
    nominals.add("PRON")
    roles = {}
    ambiguous = set()
    neg = None
    objects = {w.id for w in children if w.dep == "obj"}
    linked = [
        w
        for w in sent.words
        if w.head in objects
        and (
            w.dep == "nmod"
            and (w.pos == "PROPN" or lang in {"ms", "ar"} and w.pos == "X")
            or form(w) in negatives
        )
    ]
    for w in children + linked:
        role = None
        if form(w) in negatives or "Polarity=Neg" in w.feats:
            neg = w
        elif w.dep == "nsubj":
            role = frame[1]
        elif w.dep == "obj":
            role = frame[2]
        elif (w.dep == "iobj" and frame[1] != "BUYER") or (
            w.dep.split(":")[0] in {"obl", "nmod"}
            and any(
                t.head == w.id and t.dep == "case" and form(t) in markers
                for t in sent.words
            )
        ):
            role = COUNTERPART[frame[1]]
        if role:
            if syntax.is_form(w, syntax.vocab.complement):
                names = [
                    c
                    for c in syntax.children[w.id]
                    if c.dep == "flat" and c.pos in nominals
                ]
                if len(names) == 1:
                    w = names[0]
            if role in roles or w.pos not in nominals:
                ambiguous.add(role)
            roles[role] = w
    for role in ambiguous:
        roles.pop(role, None)
    if lang == "de" and frame[1] == "BUYER" and "BUYER" in ambiguous:
        subjects = [w for w in children if w.dep == "nsubj"]
        front = [w for w in subjects if w.id < verb.id and w.pos in {"PROPN", "PRON"}]
        # The German parser can label both names in "A kauft B etwas ab" nominative.
        if (
            len(subjects) == 2
            and len(front) == 1
            and any(w.dep == "compound:prt" and form(w) == "ab" for w in children)
            and not any(w.dep == "conj" for w in syntax.children[front[0].id])
        ):
            roles["BUYER"] = front[0]
    if (
        lang == "ar"
        and frame[0] == "LOAN"
        and verb.dep == "ccomp"
        and "LENDER" not in roles
    ):
        person = roles.get("ITEM")
        if person and person.pos == "X":
            things = [
                w
                for w in syntax.children[person.id]
                if w.dep == "nmod" and w.pos == "NOUN"
            ]
            if len(things) == 1:
                people = [
                    w
                    for w in syntax.children[things[0].id]
                    if w.pos in nominals
                    and any(
                        c.dep == "case" and form(c) in markers
                        for c in syntax.children[w.id]
                    )
                ]
                if len(people) == 1:
                    roles.update(LENDER=person, ITEM=things[0], BORROWER=people[0])
    if lang == "ms" and verb.dep == "ccomp" and frame[0] == "LOAN":
        before = syntax.words.get(verb.id - 1)
        if (
            before
            and before.end <= verb.start
            and before.dep in {"flat", "obj"}
            and (
                syntax.is_form(syntax.words[before.head], "bahawa ada")
                if before.head in syntax.words
                else False
            )
        ):
            roles.setdefault("LENDER", before)
        obj, marker, dest = (syntax.words.get(verb.id + i) for i in (1, 2, 3))
        if (
            obj
            and marker
            and dest
            and form(marker) in markers
            and obj.head == dest.head == verb.id
            and obj.dep == "compound"
            and dest.dep == "nmod"
        ):
            roles.setdefault("ITEM", obj)
            roles.setdefault("BORROWER", dest)
    if (
        lang == "da"
        and frame[0] == "GIFT"
        and {"GIVER", "ITEM"} <= roles.keys()
        and "RECIPIENT" not in roles
    ):
        # A bare name between the finite gift verb and its direct object
        # can be attached as flat to the verb instead of indirect object.
        recipient = [
            w
            for w in children
            if w.dep == "flat"
            and w.pos == "PROPN"
            and verb.id < w.id < roles["ITEM"].id
            and not any(c.dep == "case" for c in syntax.children[w.id])
        ]
        if len(recipient) == 1:
            roles["RECIPIENT"] = recipient[0]
    if lang == "ar" and frame[0] == "GIFT":
        objects = [w for w in children if w.dep == "obj" and "Case=Acc" in w.feats]
        if (
            len(objects) == 2
            and objects[0].pos in {"ADJ", "PROPN", "X", "PRON"}
            and objects[1].pos == "NOUN"
        ):
            roles.update(RECIPIENT=objects[0], ITEM=objects[1])
    if (
        lang == "ru"
        and verb.dep == "ccomp"
        and frame[0] == "LOAN"
        and "LENDER" in roles
    ):
        subject = roles["LENDER"]
        local = [
            w
            for w in sent.words
            if w.head in {verb.id, subject.id}
            or w.head
            in {c.id for c in syntax.children[subject.id] if c.dep == "orphan"}
        ]
        for role, case, parts in (
            ("BORROWER", "Case=Dat", {"PROPN", "NOUN"}),
            ("ITEM", "Case=Acc", {"NOUN"}),
        ):
            candidates = [
                w
                for w in local
                if w.pos in parts
                and (
                    case in w.feats
                    or (
                        role == "BORROWER"
                        and w.pos == "PROPN"
                        and w.dep == "amod"
                        and form(w).endswith(("у", "ю"))
                        and "Case=" not in w.feats
                    )
                )
                and not any(c.dep == "case" for c in syntax.children[w.id])
            ]
            if role not in roles and len(candidates) == 1:
                roles[role] = candidates[0]
    return roles, neg
