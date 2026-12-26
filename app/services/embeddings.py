"""One embedding space for both indexing and search."""
import math
from ollama import Client

MODEL = "embeddinggemma"
DIMENSIONS = 768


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
