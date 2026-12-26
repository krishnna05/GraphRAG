"""Prepare all model outputs before starting the database transaction."""
from app.services.embeddings import Embeddings
from app.services.llm import LanguageService
from app.storage.passages import PassageStore


def index_document(store: PassageStore, llm: LanguageService, model: str, name: str, text: str,
                   *, embeddings: Embeddings) -> int:
    if store.space != embeddings.space:
        raise ValueError("Embedding model and index must match.")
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
    return len(passages)
