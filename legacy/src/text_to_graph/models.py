"""Lazy local inference, with reproducible Hugging Face checkpoint revisions."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import batched, pairwise
from pathlib import Path
from threading import Lock

from . import backend
from .batching import isolated
from .cache import LanguageCache, default_limit
from .catalog import ASSETS, ROUTES, asset_path

# MLX model creation, warmup, and inference share a thread-local Metal stream.
_metal_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nuextract-metal")


_language_cache = None
_cache_lock = Lock()


def language_cache():
    global _language_cache
    with _cache_lock:
        if _language_cache is None:
            _language_cache = LanguageCache(default_limit())
        return _language_cache


PARSERS = {k: v["model"] for k, v in ROUTES.items()}
NUEXTRACT = ("numind/NuExtract3-mlx-4bits", "29c38269f94054282bf9ea97a20dfc6bb8bbefea")
COREF = ("biu-nlp/f-coref", "e91dfff12879495d882ba9460d0c5d5dd44ade59")


def snapshot(model):
    from huggingface_hub import snapshot_download

    folder = {NUEXTRACT: "hf/nuextract", COREF: "hf/coref"}[model]
    files = {
        k.removeprefix(folder + "/"): spec["size"]
        for k, spec in ASSETS.items()
        if k.startswith(folder + "/")
    }
    root = asset_path(folder)
    if all(
        (root / name).is_file() and (root / name).stat().st_size == size
        for name, size in files.items()
    ):
        return str(root)
    options = {
        "revision": model[1],
        "cache_dir": asset_path("hf/hub"),
        "allow_patterns": list(files),
    }
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        cached = Path(snapshot_download(model[0], local_files_only=True, **options))
        if all(
            (cached / name).is_file() and (cached / name).stat().st_size == size
            for name, size in files.items()
        ):
            return str(cached)
    except LocalEntryNotFoundError:
        pass
    return snapshot_download(model[0], **options)


def parser(lang):
    import spacy

    if ROUTES[lang]["backend"] == "installed":
        return spacy.load(PARSERS[lang])
    from .native import load_parser

    return load_parser(lang)


@lru_cache(maxsize=1)
def extractor():
    import mlx.core as mx
    from mlx_vlm import load

    model, processor = load(snapshot(NUEXTRACT), lazy=True)
    # All extractor prompts are text. Keep the checkpoint's vision weights lazy.
    mx.eval(model.language_model.parameters())
    return model, processor


def _read_roles(text, trigger, frame, roles):
    from mlx_vlm import generate

    model, processor = extractor()
    template = {role.lower(): "verbatim-string" for role in roles}
    definitions = {
        "LOAN": "The lender supplies the item temporarily and the borrower receives it.",
        "SALE": "The seller supplies the goods and the buyer acquires them.",
        "GIFT": "The giver transfers an item to the recipient.",
        "REPORT": "The speaker makes a statement. Content is what the speaker says.",
        "BEFORE": "Earlier precedes later in time, regardless of mention order.",
        "CAUSE": "The cause produces the effect.",
    }
    instructions = (
        f"Fill the missing participant roles of the {frame} event triggered by {trigger!r}. "
        f"{definitions.get(frame, 'Use the named roles of this event.')} "
        "Copy the smallest identifying source phrase exactly. Use null for absent or unclear information. "
        "Keep distinct events and speakers separate."
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        template=json.dumps(template),
        instructions=instructions,
        enable_thinking=False,
    )
    output = generate(
        model, processor, prompt=prompt, max_tokens=220, temperature=0, verbose=False
    )
    data = json.loads(output.text)
    if (
        not isinstance(data, dict)
        or set(data) != set(template)
        or any(v is not None and not isinstance(v, str) for v in data.values())
    ):
        raise ValueError("Invalid NuExtract role record")
    return {k.upper(): v for k, v in data.items() if v}


def read_roles(text, trigger, frame, roles):
    backend.selected()
    return _metal_worker.submit(
        _read_roles, text, trigger, frame, tuple(roles)
    ).result()


def resolver(nlp):
    from fastcoref import FCoref

    return FCoref(
        model_name_or_path=snapshot(COREF),
        nlp=nlp,
        device=backend.devices()["english_coreference"],
        enable_progress_bar=False,
    )


def coreference_model(bundle):
    if bundle.coref is None:
        bundle.coref = resolver(bundle.parser)
    return bundle.coref


def preload_languages(languages):
    cache = language_cache()
    languages = list(dict.fromkeys(languages))
    if not languages:
        raise ValueError("Specify at least one language code")
    unsupported = [code for code in languages if code not in ROUTES]
    if unsupported:
        raise ValueError(f"No parser for language code(s): {', '.join(unsupported)}")
    if len(languages) > cache.limit:
        raise ValueError(
            f"Requested {len(languages)} languages but the cache limit is {cache.limit}"
        )
    for code in languages:
        try:
            with cache.acquire(code, parser) as bundle:
                if code == "en":
                    coreference_model(bundle)
                elif code == "zh":
                    bundle.parser.reader("traditional")
        except Exception as exc:
            raise RuntimeError(f"Failed to preload {code}: {exc}") from exc
    return cache.resident()


def _pronoun_windows(doc, clusters):
    sentences = list(doc.sents) if doc is not None else []
    if len(sentences) > 2:
        for left, right in pairwise(sentences):
            if any(
                t.pos_ == "PRON"
                and not any(a <= t.idx < z for cluster in clusters for a, z in cluster)
                for t in right
            ):
                yield left.start_char, right.end_char


def coreference_batch(sources, docs, bundle):
    coref = coreference_model(bundle)

    def predict(texts):
        predictions = coref.predict(texts=list(texts), max_tokens_in_batch=2048)
        rows = []
        for text, prediction in zip(texts, predictions, strict=True):
            mentions = prediction.get_clusters(as_strings=False)
            if any(
                not 0 <= start < end <= len(text)
                for cluster in mentions
                for start, end in cluster
            ):
                raise ValueError("Unaligned coreference span")
            rows.append(mentions)
        return rows

    clusters = isolated(sources, predict)

    def windows():
        for i, (source, doc, primary) in enumerate(
            zip(sources, docs, clusters, strict=True)
        ):
            if isinstance(primary, Exception):
                continue
            try:
                intervals = list(_pronoun_windows(doc, primary))
            except Exception as exc:  # noqa: BLE001 - isolate invalid sentence annotations
                clusters[i] = exc
                continue
            for start, end in intervals:
                yield i, start, source[start:end]

    for group in batched(windows(), 4):
        results = isolated([text for _, _, text in group], predict)
        for (i, base, _), result in zip(group, results, strict=True):
            if isinstance(result, Exception):
                clusters[i] = result
            elif not isinstance(clusters[i], Exception):
                clusters[i].extend(
                    [[(base + a, base + z) for a, z in mentions] for mentions in result]
                )
    return clusters


NOUN_CODES = {"E": "event", "N": "non_event", "U": "unclear"}


@lru_cache(maxsize=1)
def _nominal_decoder():
    from .nominal_decode import NominalDecoder

    return NominalDecoder(*extractor())


def classify_occurrences(
    text, candidates, choices, instructions, *, compact_nominals=True
):
    """Classify fixed source occurrences on the same Metal worker as role filling."""

    compact = compact_nominals and tuple(choices) == tuple(NOUN_CODES.values())
    labels = tuple(NOUN_CODES) if compact else choices
    if compact:
        instructions += " Output codes: E for event, N for non_event, U for unclear."

    def infer():
        from mlx_vlm import generate

        model, processor = extractor()
        schema = {key: list(labels) for key in candidates}
        bounds = list(candidates.values())
        # Keep one original sentence and identify target occurrences explicitly.
        # Long sentences get an exact local excerpt for each requested target.
        if len(text) <= 2500:
            context = text
        else:
            context = "\n".join(text[max(0, a - 220) : z + 220] for a, z in bounds)
        if list(candidates) == ["sense"]:
            a, z = bounds[0]
            prompt_instructions = instructions + " Target expression: " + text[a:z]
            if text.count(text[a:z]) > 1:
                context = (
                    text[max(0, a - 180) : a]
                    + "⟦"
                    + text[a:z]
                    + "⟧"
                    + text[z : z + 180]
                )
        else:
            targets = []
            for key, (a, z) in candidates.items():
                surface = text[a:z]
                target = {"id": key, "text": surface, "span": [a, z]}
                if text.count(surface) > 1:
                    previous = text.rfind(surface, 0, a)
                    following = text.find(surface, z)
                    left = max(
                        0, a - 160, previous + len(surface) if previous >= 0 else 0
                    )
                    right = min(z + 160, following if following >= 0 else len(text))
                    target["local_context"] = (
                        text[left:a] + "⟦" + surface + "⟧" + text[z:right]
                    )
                targets.append(target)
            context += "\nCandidates " + json.dumps(targets, ensure_ascii=False)
            prompt_instructions = instructions
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": context}]}],
            template=json.dumps(schema),
            instructions=prompt_instructions,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        result = None
        if compact:
            try:
                result = _nominal_decoder().classify(prompt, schema)
            except (ImportError, RuntimeError, ValueError):
                logging.getLogger(__name__).debug(
                    "Falling back to token-by-token noun decoding", exc_info=True
                )
        if result is None:
            response = generate(
                model,
                processor,
                prompt=prompt,
                temperature=0,
                max_tokens=24 * len(schema) + 16,
                verbose=False,
            )
            result = json.loads(response.text)
        if (
            not isinstance(result, dict)
            or result.keys() != schema.keys()
            or any(v not in labels for v in result.values())
        ):
            raise ValueError("Invalid occurrence classifications")
        if compact:
            return {key: NOUN_CODES[value] for key, value in result.items()}
        return result

    backend.selected()
    return _metal_worker.submit(infer).result()
