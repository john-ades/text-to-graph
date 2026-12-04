"""Extract each English sentence with one shared AMRBART model."""

import os
import re
from functools import lru_cache
from itertools import chain
from threading import Lock

import penman
import pysbd

from .graph import DocumentGraph, Segment, SemanticGraph, Source
from .setup import FILES, model_dir

PARAGRAPH_BREAK = re.compile(r"(?:\r\n|\r(?!\n)|\n)[^\S\r\n]*(?:\r\n|\r|\n)")
MODEL_LOCK = Lock()
DECODER_LIMIT = 1024


class ModelUnavailable(RuntimeError):
    """The requested local checkpoint or device could not be opened."""


def sentence_spans(text: str):
    segmenter = pysbd.Segmenter(language="en", clean=False, char_span=True)
    start = 0
    breaks = (match.span() for match in PARAGRAPH_BREAK.finditer(text))
    for end, next_start in chain(breaks, [(len(text), len(text))]):
        paragraph = text[start:end]
        left = start
        # Detect boundaries on a same-length view so a physical line wrap can
        # occur inside a sentence. The model always receives the original slice.
        view = re.sub(r"[\r\n]", " ", paragraph)
        boundaries = segmenter.segment(view) if view.strip() else ()
        for boundary in boundaries:
            right = start + boundary.end
            if right > end:
                raise ValueError("Sentence boundary lies outside its source paragraph")
            if span := _trim(text, left, right):
                yield span
            left = right
        if span := _trim(text, left, end):
            yield span
        start = next_start


def _trim(text: str, start: int, end: int):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def device_name() -> str:
    device = os.environ.get("TEXT_TO_GRAPH_DEVICE", "cpu")
    if device not in ("cpu", "mps"):
        raise ModelUnavailable("TEXT_TO_GRAPH_DEVICE must be cpu or mps")
    return device


@lru_cache(maxsize=1)
def _load_model():
    # Called under MODEL_LOCK, including on the first concurrent requests.
    path = model_dir()
    if not all((path / filename).is_file() for filename in FILES):
        raise ModelUnavailable(f"Run text-to-graph-setup to install AMRBART in {path}")

    import torch
    from transformers import BartForConditionalGeneration

    from ._amrbart.tokenization_bart import AMRBartTokenizer

    device = device_name()
    if device == "mps" and not torch.backends.mps.is_available():
        raise ModelUnavailable("The requested PyTorch MPS device is unavailable")
    torch.set_num_threads(3)
    try:
        tokenizer = AMRBartTokenizer.from_pretrained(path, local_files_only=True)
        model = (
            BartForConditionalGeneration.from_pretrained(path, local_files_only=True)
            .eval()
            .to(device)
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise ModelUnavailable(f"Could not load AMRBART on {device}: {exc}") from exc
    return tokenizer, model


def warmup():
    with MODEL_LOCK:
        _load_model()


def parse_sentence(text: str, segment_id: str, start: int, end: int) -> Segment:
    import torch

    with MODEL_LOCK, torch.inference_mode():
        tokenizer, model = _load_model()
        ids = tokenizer.encode(text, verbose=False) + [
            tokenizer.amr_bos_token_id,
            tokenizer.mask_token_id,
            tokenizer.amr_eos_token_id,
        ]
        capacity = model.config.max_position_embeddings
        if len(ids) > capacity:
            return Segment(
                segment_id,
                start,
                end,
                "input_limit",
                detail=f"{len(ids)} encoder tokens exceed {capacity}",
            )
        output = model.generate(
            torch.tensor([ids], device=model.device),
            num_beams=5,
            max_length=DECODER_LIMIT,
            no_repeat_ngram_size=0,
            min_length=0,
            length_penalty=1.0,
            decoder_start_token_id=tokenizer.amr_bos_token_id,
            eos_token_id=tokenizer.amr_eos_token_id,
        )[0].tolist()
        if len(output) >= DECODER_LIMIT:
            return Segment(
                segment_id,
                start,
                end,
                "output_limit",
                detail=f"Reached {DECODER_LIMIT} decoder tokens",
            )
        if not output or output[-1] != tokenizer.amr_eos_token_id:
            return Segment(
                segment_id, start, end, "invalid", detail="Missing AMR end token"
            )
        tokens = [tokenizer.bos_token_id] + [
            tokenizer.eos_token_id if token == tokenizer.amr_eos_token_id else token
            for token in output[1:]
        ]
        try:
            native, state, _ = tokenizer.decode_amr(tokens)
        except (ValueError, penman.exceptions.PenmanError) as exc:
            return Segment(segment_id, start, end, "invalid", detail=str(exc))
    if state.name == "BACKOFF":
        return Segment(
            segment_id,
            start,
            end,
            "backoff",
            detail="The decoder returned a placeholder",
        )
    if state.name not in ("OK", "FIXED"):
        return Segment(
            segment_id,
            start,
            end,
            "invalid",
            detail=f"Unknown decoder status {state.name}",
        )
    try:
        graph = SemanticGraph.from_penman(penman.encode(native), segment_id)
    except (ValueError, penman.exceptions.PenmanError) as exc:
        return Segment(segment_id, start, end, "invalid", detail=str(exc))
    return Segment(
        segment_id, start, end, "repaired" if state.name == "FIXED" else "ok", graph
    )


def extract_graph(text: str, language_code: str = "en") -> DocumentGraph:
    if not isinstance(text, str):
        raise TypeError("Expected a string of English prose")
    if language_code != "en":
        raise ValueError("AMRBART accepts English prose (en)")
    source = Source.from_text(text)
    segments = [
        parse_sentence(text[start:end], f"s{i}", start, end)
        for i, (start, end) in enumerate(sentence_spans(text), start=1)
    ]
    if not segments:
        return DocumentGraph(source, [], "empty")
    return DocumentGraph(
        source,
        segments,
        "complete" if all(s.status == "ok" for s in segments) else "partial",
    )
