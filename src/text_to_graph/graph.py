"""Lossless source storage and a JSON representation of native PENMAN triples."""

import base64
import hashlib
import zlib
from dataclasses import asdict, dataclass
from typing import Literal

import penman
from penman.models.amr import model as AMR

from .setup import MODEL, REVISION


@dataclass
class Source:
    sha256: str
    data: str
    encoding: Literal["utf-8+zlib+base64"] = "utf-8+zlib+base64"
    offset_unit: Literal["unicode_codepoint"] = "unicode_codepoint"

    @classmethod
    def from_text(cls, text: str):
        raw = text.encode("utf-8")
        return cls(
            hashlib.sha256(raw).hexdigest(),
            base64.b64encode(zlib.compress(raw)).decode("ascii"),
        )

    def text(self) -> str:
        return zlib.decompress(base64.b64decode(self.data)).decode("utf-8")


@dataclass
class Node:
    id: str
    concept: str


@dataclass
class Edge:
    source: str
    role: str
    target: str


@dataclass
class Attribute:
    source: str
    role: str
    value: str  # PENMAN constant, including its lexical spelling and quotes, if any


@dataclass
class SemanticGraph:
    root: str
    nodes: list[Node]
    edges: list[Edge]
    attributes: list[Attribute]

    @classmethod
    def from_penman(cls, notation: str, scope: str):
        # AMR defines lexical roles such as :consist-of. A generic PENMAN
        # decoder would reverse that edge and invent a :consist relation.
        native = penman.decode(notation, model=AMR)
        ids = {var: f"{scope}.{var}" for var in native.variables()}
        instances = native.instances()
        if (
            native.top not in ids
            or not instances
            or len(instances) != len(ids)
            or {var for var, _, _ in instances} != ids.keys()
            or any(concept is None for _, _, concept in instances)
        ):
            raise ValueError("AMR graph has a missing root or an undefined concept")
        attributes = native.attributes()
        if any(value is None for _, _, value in attributes):
            raise ValueError("AMR graph has a missing attribute value")
        return cls(
            root=ids[native.top],
            nodes=[Node(ids[var], concept) for var, _, concept in instances],
            edges=[Edge(ids[src], role, ids[tgt]) for src, role, tgt in native.edges()],
            attributes=[
                Attribute(ids[src], role, value) for src, role, value in attributes
            ],
        )

    def to_penman(self) -> str:
        # PENMAN variables are local to each graph. Restore their original names
        # so a constant that resembles a document-scoped ID stays a constant.
        def var(scoped: str) -> str:
            return scoped.split(".", 1)[1]

        triples = (
            [(var(n.id), ":instance", n.concept) for n in self.nodes]
            + [(var(e.source), e.role, var(e.target)) for e in self.edges]
            + [(var(a.source), a.role, a.value) for a in self.attributes]
        )
        return penman.encode(penman.Graph(triples, top=var(self.root)), model=AMR)


SegmentStatus = Literal[
    "ok", "repaired", "input_limit", "output_limit", "backoff", "invalid"
]


@dataclass
class Segment:
    id: str
    start: int
    end: int
    status: SegmentStatus
    graph: SemanticGraph | None = None
    detail: str | None = None


@dataclass
class DocumentGraph:
    source: Source
    segments: list[Segment]
    status: Literal["complete", "partial", "empty"]
    schema_version: Literal[2] = 2
    language: Literal["en"] = "en"
    model: str = MODEL
    model_revision: str = REVISION

    def to_dict(self):
        return asdict(self)

    def to_penman(self) -> str:
        blocks = []
        for s in self.segments:
            header = (
                f"# ::id {s.id} ::start {s.start} ::end {s.end} ::status {s.status}"
            )
            blocks.append(header + "\n" + s.graph.to_penman() if s.graph else header)
        return "\n\n".join(blocks)
