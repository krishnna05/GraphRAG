"""Provider-specific vector spaces for indexing and retrieval."""
import math
from enum import Enum
from typing import Protocol

from ollama import Client

from app.ingestion.chunker import Chunk, split_document


class Space(Enum):
    """Trusted schema identifiers. Existing Ollama indexes remain unchanged."""
    OLLAMA = ("embeddinggemma", 768, "chunk_embeddinggemma", "embedding")
    MINILM = ("sentence-transformers/all-MiniLM-L6-v2", 384, "chunk_minilm_v2", "embedding_minilm")

    def __init__(self, model, dimensions, index, field):
        self.model = model
        self.dimensions = dimensions
        self.index = index
        self.field = field


class Embeddings(Protocol):
    space: Space

    def split(self, name: str, text: str) -> list[Chunk]: ...
    def encode(self, texts: list[str]) -> list[list[float]]: ...


class OllamaEmbeddings:
    space = Space.OLLAMA
    split = staticmethod(split_document)

    def __init__(self, client: Client):
        self.client = client

    def encode(self, texts: list[str]) -> list[list[float]]:
        return embed(self.client, texts)


MODEL = Space.OLLAMA.model
DIMENSIONS = Space.OLLAMA.dimensions


def embed(client: Client, texts: list[str]) -> list[list[float]]:
    vectors = []
    for offset in range(0, len(texts), 16):
        batch = texts[offset:offset + 16]
        result = client.embed(model=MODEL, input=batch, truncate=False).embeddings
        if len(result) != len(batch):
            raise ValueError("Ollama returned an unexpected embedding count.")
        for vector in result:
            if len(vector) != DIMENSIONS or not all(map(math.isfinite, vector)) or not any(vector):
                raise ValueError(f"Invalid {MODEL} embedding. Expected {DIMENSIONS} finite values and nonzero norm.")
            vectors.append(list(vector))
    return vectors
