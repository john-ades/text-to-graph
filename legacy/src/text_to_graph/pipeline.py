"""Route original source passages and assemble their evidence in document coordinates."""

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

from . import models
from .batching import isolated
from .catalog import LANGUAGES, ROUTES, asset_path
from .graph import Builder, DocumentGraph
from .role_reader import RoleReader
from .semantics import Interpretation

MAX_PASSAGE_CHARS = 12_000


def language(text):
    os.environ.setdefault(
        "FTLANG_CACHE", str(asset_path("detector/lid.176.ftz").parent)
    )
    from ftlangdetect import detect

    ranked = detect(text=text, low_memory=True, k=8)
    first = ranked[0]
    if first["score"] < 0.5 and text.casefold() != text:
        folded_choices = detect(text=text.casefold(), low_memory=True, k=8)
        folded = folded_choices[0]
        if folded["score"] > first["score"]:
            return {
                **folded,
                "original_detection": first,
                "method": "casefold_recheck",
                "choices": folded_choices,
            }
    return {**first, "choices": ranked}


def regions(text, primary):
    """Recheck substantive sentences for language switches, retaining contiguous context."""
    start = 0
    route = primary
    for block in re.finditer(r"[^\r\n]+", text):
        paragraph = block[0]
        paragraph_route = primary
        if (
            len(paragraph.split()) >= 6 or len(paragraph.strip()) >= 30
        ) and paragraph.strip() != text.strip():
            reading = language(paragraph)
            if reading["score"] >= 0.5:
                paragraph_route = reading
        for match in re.finditer(r"[^.!?。！？؟।]+[.!?。！？؟।]*", paragraph):
            chosen = paragraph_route
            if (len(match[0].split()) >= 10 or len(match[0].strip()) >= 48) and match[
                0
            ].strip() != paragraph.strip():
                reading = language(match[0])
                if reading["score"] >= 0.92:
                    chosen = reading
            offset = block.start() + match.start()
            if route["lang"] != chosen["lang"]:
                if start < offset:
                    yield start, offset, route
                start = offset
            route = chosen
    yield start, len(text), route


def bounded(text, start, end):
    # Keep parser and resolver inputs bounded even on a single unpunctuated line.
    while end - start > MAX_PASSAGE_CHARS:
        window = text[start : start + MAX_PASSAGE_CHARS]
        cuts = list(re.finditer(r"[.!?。！？؟।](?=\s)|\n", window))
        cut = cuts[-1].end() if cuts else max(1, window.rfind(" "))
        if cut < 1000:
            cut = len(window)
        yield start, start + cut
        start += cut
    if start < end:
        yield start, end


@lru_cache(maxsize=1)
def package_versions():
    packages = {}
    for name in (
        "mlx-vlm",
        "mlx",
        "fastcoref",
        "spacy",
        "transformers",
        "fasttext-langdetect",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return packages


@dataclass
class Passage:
    builder: Builder
    index: int
    source: str
    route: dict
    doc: object = None
    clusters: list = field(default_factory=list)
    compare: object = None
    word_senses: bool = False

    def fail(self, stage, error):
        self.route["stages"][stage] = {"status": "unavailable", "reason": str(error)}
        self.builder.graph.profile["status"] = "partial"


def prepare(b, index, language_code, *, word_senses=False):
    text = b.text
    profile = b.graph.profile
    profile.update(
        vocabulary_version="5",
        status="complete",
        routes=[],
        models={"nuextract": list(models.NUEXTRACT), "coreference": list(models.COREF)},
        packages=package_versions().copy(),
    )
    if not text.strip():
        return
    try:
        if language_code:
            primary = {"lang": language_code, "score": None, "method": "explicit"}
            parts = [(0, len(text), primary)]
        else:
            primary = language(text)
            parts = list(regions(text, primary))
        profile["language"] = primary
    except Exception as exc:  # noqa: BLE001 - record detector failures in the graph
        parts = [(0, len(text), {"lang": "und", "score": 0})]
        profile.update(status="partial", language_error=str(exc))
    from .discourse import split_routes

    speakers = {}
    for a, z, reading, speaker, direction in split_routes(text, parts):
        lang, score = reading["lang"], reading["score"]
        for start, end in bounded(text, a, z):
            source = text[start:end]
            if not source.strip():
                continue
            route = {
                "start": start,
                "end": end,
                "language": lang,
                "score": score,
                "parser": models.PARSERS.get(lang),
                "backend": ROUTES.get(lang, {}).get("backend"),
                "routing_status": "explicit"
                if score is None
                else "tentative"
                if score < 0.5
                else "detected",
                "stages": {},
            }
            if speaker:
                label = b.span(*speaker, lang)
                name = text[slice(*speaker)].casefold()
                if name not in speakers:
                    speakers[name] = b.node("entity", label, suffix="speaker")
                entity = speakers[name]
                if label not in b.nodes[entity]["evidence"]:
                    b.nodes[entity]["evidence"].append(label)
                route["turn_speaker"] = entity
            if direction:
                route["stage_direction"] = True
            if "choices" in reading and len(source) <= 400:
                from .routing import alternate, cutoff

                route["detector_cutoff"] = cutoff(source)
                if score < route["detector_cutoff"]:
                    route["routing_status"] = "tentative"
                challenger = alternate(reading["choices"], source)
                if challenger:
                    route["alternate"] = challenger
            profile["routes"].append(route)
            yield Passage(b, index, source, route, word_senses=word_senses)


def resolve_references(group, bundle):
    texts = [p.source for p in group]
    results = models.coreference_batch(texts, [p.doc for p in group], bundle)
    for p, result in zip(group, results, strict=True):
        if isinstance(result, Exception):
            p.fail("coreference", result)
        else:
            p.clusters = result
            p.route["stages"]["coreference"] = {"status": "complete"}


def parse_group(lang, group, *, coreference=True):
    texts = [p.source for p in group]
    if lang != "en":
        for p in group:
            p.route["stages"]["coreference"] = {
                "status": "unqualified",
                "language": lang,
            }
    try:
        if lang not in models.PARSERS:
            raise ValueError(f"No registered parser for {lang}")
        with models.language_cache().acquire(lang, models.parser) as bundle:
            parser = bundle.parser

            def parse(items):
                if len(items) > 1 and hasattr(parser, "pipe"):
                    return parser.pipe(items, batch_size=len(items))
                return map(parser, items)

            for p, doc in zip(group, isolated(texts, parse), strict=True):
                if isinstance(doc, Exception):
                    p.fail("parser", doc)
                else:
                    p.doc = doc
                    p.route["parser"] = getattr(doc, "parser_name", p.route["parser"])
                    p.route["stages"]["parser"] = {
                        "status": "complete",
                        "version": parser.meta["version"],
                    }
            if lang == "en" and coreference:
                resolve_references(group, bundle)
    except Exception as exc:  # noqa: BLE001 - capture provider-specific failures under the active stage
        for p in group:
            for stage in ("parser", "coreference"):
                if stage not in p.route["stages"]:
                    p.fail(stage, exc)


def resolve_alternate(p):
    from .routing import evidence

    route = p.route
    choice = route.get("alternate")
    if choice is None:
        return
    first, second = route["language"], choice["lang"]
    # Use an isolated profile so an unavailable alternate cannot spoil the
    # primary graph. Acquire the second parser after releasing the first.
    trial = Passage(
        Builder(p.builder.text),
        p.index,
        p.source,
        {
            **route,
            "language": second,
            "parser": models.PARSERS[second],
            "backend": ROUTES[second]["backend"],
            "stages": {},
        },
        word_senses=p.word_senses,
    )
    parse_group(second, [trial], coreference=False)
    if trial.doc is None:
        route["routing_decision"] = "alternate_unavailable"
        return
    left = evidence(p.doc, first, p.source, other=second) if p.doc is not None else 0
    right = evidence(trial.doc, second, p.source, other=first)
    route["routing_comparison"] = {first: left, second: right}
    if right >= left + 2:
        route.update(
            language=second,
            score=choice["score"],
            parser=trial.route["parser"],
            backend=trial.route["backend"],
            stages=trial.route["stages"],
            routing_status="parser_supported",
            routing_decision="switched",
        )
        p.doc, p.clusters = trial.doc, trial.clusters
        if second == "en":
            try:
                with models.language_cache().acquire("en", models.parser) as bundle:
                    resolve_references([p], bundle)
            except Exception as exc:  # noqa: BLE001 - preserve a valid winning parse
                p.fail("coreference", exc)
    elif left >= right + 2:
        route["routing_status"] = "parser_supported"
        route["routing_decision"] = "confirmed"
    else:
        route["routing_decision"] = "compare_answers"
        trial.route["routing_status"] = "trial"
        p.compare = trial


def passage_batches(passages):
    group = []
    characters = 0
    for passage in passages:
        length = len(passage.source)
        if group and (len(group) == 8 or characters + length > MAX_PASSAGE_CHARS):
            yield group
            group = []
            characters = 0
        group.append(passage)
        characters += length
    if group:
        yield group


def extract_many(documents):
    """Return a DocumentGraph or an exception for each (text, language[, word_senses]) item."""
    models.backend.selected()
    results = [None] * len(documents)
    builders = {}
    enrich = set()
    comparisons = defaultdict(list)

    def passages():
        for index, document in enumerate(documents):
            try:
                if len(document) == 2:
                    text, code = document
                    word_senses = False
                else:
                    if len(document) == 4:
                        text, code, word_senses, graphiti = document
                        if not isinstance(graphiti, bool):
                            raise TypeError("graphiti must be a boolean")
                        if graphiti:
                            enrich.add(index)
                    else:
                        text, code, word_senses = document
                    if not isinstance(word_senses, bool):
                        raise TypeError("word_senses must be a boolean")
                if not isinstance(text, str):
                    raise TypeError("text must be a string")
                if code is not None and code not in LANGUAGES:
                    raise ValueError("Unknown detector language code")
                builder = Builder(text)
                builders[index] = builder
                results[index] = builder.graph
                yield from prepare(builder, index, code, word_senses=word_senses)
            except Exception as exc:  # noqa: BLE001 - isolate document preparation failures
                results[index] = exc

    for group in passage_batches(passages()):
        languages = defaultdict(list)
        for p in group:
            languages[p.route["language"]].append(p)
        for lang, items in languages.items():
            parse_group(lang, items)
        for p in group:
            try:
                resolve_alternate(p)
                assemble(p)
                if p.route["routing_status"] == "tentative":
                    if p.compare is not None:
                        assemble(p.compare)
                    comparisons[p.index].append(p)
            except Exception as exc:  # noqa: BLE001 - isolate graph assembly failures
                results[p.index] = exc
    from .quotation import resolve_quotes

    for index, builder in builders.items():
        if results[index] is builder.graph:
            try:
                resolve_quotes(builder)
                from .routing import retain_agreement

                for p in comparisons[index]:
                    other = p.compare.builder if p.compare else None
                    if other:
                        resolve_quotes(other)
                    retain_agreement(builder, other, p.route)
                from .discourse import attribute

                attribute(builder)
                if index in enrich:
                    from .enrichment import enrich_graph

                    enrich_graph(builder)
            except Exception as exc:  # noqa: BLE001 - isolate finalization failures by document
                results[index] = exc
    return results


def extract_graph(
    text: str, *, language_code=None, word_senses: bool = False, graphiti: bool = False
) -> DocumentGraph:
    graph = extract_many([(text, language_code, word_senses, graphiti)])[0]
    if isinstance(graph, Exception):
        raise graph
    return graph


def assemble(p):
    b, doc, clusters, route = p.builder, p.doc, p.clusters, p.route
    lang, start = route["language"], route["start"]
    native = lang not in {"en", "fr", "es"}
    if native:
        from .native import QUALIFIED

        route["canonical_constructions"] = (
            ["loan", "sale", "gift", "speech", "appointment"]
            if lang in QUALIFIED
            and doc is not None
            and (
                route["routing_status"] != "tentative"
                or route.get("routing_decision") == "compare_answers"
            )
            else []
        )
        b.graph.profile["status"] = "partial"
    reader = RoleReader(p)
    if doc is not None and native:
        from .native import interpret

        interpret(
            b,
            doc,
            start,
            lang,
            source=p.source,
            qualified=bool(route["canonical_constructions"]),
            reader=reader,
        )
    elif doc is not None:
        Interpretation(b, doc, start, lang, clusters, reader).run()

    from .mentions import attach_mentions, copular_states

    attach_mentions(p, reader)
    copular_states(p)
    if p.word_senses:
        from .senses import assign

        assign(p, reader)
    else:
        route["stages"]["lexical_senses"] = {
            "status": "skipped",
            "calls": 0,
            "candidates": 0,
        }
