from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Doc:
    doc_id: str
    title: str
    url: str
    text: str


@dataclass(frozen=True, slots=True)
class Query:
    query_id: str
    split: str
    text: str


@dataclass(frozen=True, slots=True)
class Qrel:
    query_id: str
    doc_id: str
    relevance: int


@dataclass(frozen=True, slots=True)
class Variant:
    variant_id: str
    kind: str
    text: str


@dataclass(frozen=True, slots=True)
class Hit:
    doc_id: str
    rank: int
    score: float
    source: str
    variant_id: str

@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    n_tokens: int
