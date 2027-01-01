"""Prepare all model outputs before starting the database transaction."""
from collections.abc import Sequence
from dataclasses import dataclass

from app.ingestion.chunker import split_document
from app.models import GraphEdge, GraphNode
from app.services.embeddings import Embeddings
from app.services.llm import LanguageService
from app.storage.passages import PassageStore


@dataclass(frozen=True)
class IngestionResult:
    count: int
    nodes: list[GraphNode]
    edges: list[GraphEdge]


def index_document(
    store: PassageStore, llm: LanguageService, model: str, name: str, text: str,
    *, embeddings: Embeddings | None = None,
) -> IngestionResult:
    if store.space != (embeddings.space if embeddings else None):
        raise ValueError("Embedding model and index must match.")
    vectors: Sequence[list[float] | None]
    if embeddings is None:
        chunks = split_document(name, text)
        vectors = [None] * len(chunks)
    else:
        chunks = embeddings.split(name, text)
        vectors = embeddings.encode([chunk.text for chunk in chunks])
    passages = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        nodes, edges = llm.extract_graph_elements(chunk.text, chunk.document_name, model)
        keys = {node.entity_key for node in nodes}
        if "" in keys or any(
            edge.source_entity_key not in keys or edge.target_entity_key not in keys
            for edge in edges
        ):
            raise ValueError("Extraction produced an invalid entity or relationship. Retry ingestion.")
        passages.append((chunk, vector, nodes, edges))
    store.save(passages)
    return IngestionResult(
        len(passages),
        [node for _, _, nodes, _ in passages for node in nodes],
        [edge for _, _, _, edges in passages for edge in edges],
    )
