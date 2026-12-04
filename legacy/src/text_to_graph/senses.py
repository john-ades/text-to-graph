"""Source-grounded WordNet readings. A lexical identifier can exist without a domain frame."""

from collections import defaultdict
from itertools import batched

from . import lexicon
from .clause_rules import qualify_content
from .transfers import DEFINITIONS, literal, word_mention
from .vocabulary import PROJECTIONS

# Pinned WordNet senses whose definition fixes a direction or communicative act.
CROSSWALK = {
    "i26422": ("REPORT", "SPEAKER"),
    "i26463": ("REPORT", "SPEAKER"),
    "i26632": ("REPORT", "SPEAKER"),
    "i32788": ("SALE", "BUYER"),
    "i32953": ("SALE", "SELLER"),
}
LETTERS = "ABCDEF"


def candidates(word, syntax, pos):
    particles = [
        c for c in syntax.children[word.id] if c.dep in {"compound:prt", "prt", "fixed"}
    ]
    if particles:
        form = " ".join(
            w.lemma for w in sorted([word, *particles], key=lambda w: w.start)
        )
        # A particle can change the meaning completely.
        return lexicon.lookup(syntax.lang, form, pos)
    return lexicon.lookup(syntax.lang, word.lemma, pos)


def apply_frame(b, event, ili, edges):
    node = b.nodes[event]
    if node["canonical_id"] or ili not in CROSSWALK:
        return
    frame, subject_role = CROSSWALK[ili]
    roles = defaultdict(list)
    for edge in edges:
        roles[edge["predicate"]].append(edge)
    if len(roles["SUBJECT"]) != 1:
        return
    subject = roles["SUBJECT"][0]
    if frame == "REPORT":
        clauses = [
            e for e in roles["CONTENT"] if b.nodes[e["target"]]["kind"] == "event"
        ]
        if not clauses:
            return
    elif len(roles["OBJECT"]) != 1:
        return
    node.update(canonical_id=frame, mapping_status="mapped", frame_source="wordnet")
    b.edge(event, subject_role, subject["target"], subject["evidence"])
    if frame == "REPORT":
        for clause in clauses:
            qualify_content(b, event, clause["target"], subject["target"])
    else:
        goods = roles["OBJECT"][0]
        b.edge(event, "GOODS", goods["target"], goods["evidence"])
        if node["scope"]["modality"] != "unknown":
            for actor, predicate, item in PROJECTIONS[frame]:
                if actor == subject_role:
                    b.edge(
                        subject["target"],
                        predicate,
                        goods["target"],
                        subject["evidence"] + goods["evidence"],
                        source_event=event,
                        rule=f"{actor}.{item}",
                        scope=node["scope"].copy(),
                    )
    b.graph.unresolved[:] = [
        r
        for r in b.graph.unresolved
        if not (r.get("kind") == "predicate" and r.get("event") == event)
    ]


def assign(p, reader):
    from .mentions import syntax_sentences

    b = p.builder
    lang = p.route["language"]
    stage = p.route["stages"]["lexical_senses"] = {
        "status": "skipped",
        "calls": 0,
        "candidates": 0,
    }
    if lang not in lexicon.LANGUAGES or p.doc is None:
        return
    if not lexicon.asset_path(lexicon.INDEX).is_file():
        stage.update(
            status="unavailable",
            reason="WordNet index is missing. Run text-to-graph-setup --lexicon-only.",
        )
        b.graph.profile["status"] = "partial"
        return
    stage["index"] = lexicon.INDEX
    events = defaultdict(list)
    for node in b.graph.nodes:
        if node["kind"] == "event":
            events[node["evidence"][0]].append(node)
    edges = defaultdict(list)
    for edge in b.graph.edges:
        edges[edge["source"]].append(edge)
    for syntax, text, start in syntax_sentences(p):
        pending = []
        for w in syntax.words.values():
            anchor = f"s:{p.route['start'] + w.start}:{p.route['start'] + w.end}"
            nodes = events.get(anchor)
            if not nodes or w.pos not in {"VERB", "NOUN"}:
                continue
            senses = candidates(w, syntax, "v" if w.pos == "VERB" else "n")
            if not senses:
                continue
            if w.pos == "NOUN":
                # The noun reader has already checked this occurrence in context.
                if len(senses) == 1 and senses[0][2] in {
                    "noun.event",
                    "noun.act",
                    "noun.process",
                }:
                    for node in nodes:
                        if node.get("reader") == "nuextract":
                            node["sense_id"] = "ili:" + senses[0][0]
                continue
            if all(n["canonical_id"] for n in nodes):
                # A qualified frame already selected the meaning. Only annotate
                # if a unique dictionary sense has that exact frame and direction.
                for n in nodes:
                    roles = {e["predicate"] for e in edges[n["id"]]}
                    supported = [
                        ili
                        for ili, _, _ in senses
                        if ili in CROSSWALK
                        and CROSSWALK[ili][0] == n["canonical_id"]
                        and CROSSWALK[ili][1] in roles
                    ]
                    if len(supported) == 1 and len(senses) == 1:
                        n["sense_id"] = "ili:" + supported[0]
                continue
            if len(senses) <= len(LETTERS):
                pending.append((w, nodes, senses))
        for batch in batched(pending, 3):
            spans, definitions = {}, []
            size = max(len(senses) for _, _, senses in batch)
            for i, (word, _, senses) in enumerate(batch):
                key = f"w{i}"
                spans[key] = (word.start - start, word.end - start)
                definitions.append(
                    key
                    + " "
                    + "; ".join(
                        f"{letter} = {gloss}"
                        for letter, (_, gloss, _) in zip(LETTERS, senses)
                    )
                )
            result = reader.classify(
                "lexical_senses",
                text,
                spans,
                (*LETTERS[:size], "unclear"),
                "Select the definition of each marked expression in this sentence. "
                "Choose unclear when no definition fits or several are plausible. "
                + "\n".join(definitions),
            )
            for key, (word, nodes, senses) in zip(spans, batch, strict=True):
                choice = result.get(key)
                if choice not in tuple(LETTERS[: len(senses)]):
                    continue
                ili = senses[LETTERS.index(choice)][0]
                frame = CROSSWALK[ili][0] if ili in CROSSWALK else None
                if frame in DEFINITIONS:
                    a, z = spans[key]
                    obj = next(
                        (
                            c.lemma
                            for c in syntax.children[word.id]
                            if c.dep in {"obj", "dobj"}
                        ),
                        None,
                    )
                    if word_mention(text, a, z) or not literal(
                        reader, frame, text, a, z, obj, offset=start
                    ):
                        continue
                for node in nodes:
                    node["sense_id"] = "ili:" + ili
                    apply_frame(b, node["id"], ili, edges[node["id"]])
