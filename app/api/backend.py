"""Backend resources shared by query threads and the ingestion worker."""
from contextlib import contextmanager

import httpx

from app.config import load_settings
from app.ingestion.pipeline import index_document
from app.retrieval.pipeline import generate_answer, retrieve_passages
from app.services.factory import embedding_service, language_service
from app.services.embeddings import OllamaEmbeddings
from app.services.llm import OllamaService
from app.storage.neo4j_store import Neo4jGraphStore
from app.storage.passages import PassageStore


class Backend:
    def __init__(self, graph, store, encoder, llm, model, *, ollama_host=None):
        self.graph = graph
        self.store = store
        self.encoder = encoder
        self.llm = llm
        self.model = model
        self.ollama_host = ollama_host

    def ingest(self, name, text):
        return index_document(self.store, self.llm, self.model, name, text, embeddings=self.encoder).count

    def retrieve(self, question, mode):
        return retrieve_passages(question, self.graph, mode, self.store, self.encoder)

    def answer(self, question, mode):
        hits, trace = self.retrieve(question, mode)
        return generate_answer(question, self.llm, self.model, hits, trace)

    def check(self):
        self.graph.db_driver.verify_connectivity()
        required = []
        if isinstance(self.llm, OllamaService):
            required.append(self.model)
        if isinstance(self.encoder, OllamaEmbeddings):
            required.append(self.encoder.space.model)
        if required and self.ollama_host != "https://ollama.com":
            response = httpx.get(self.ollama_host + "/api/tags", timeout=3)
            response.raise_for_status()
            installed = {m["name"] for m in response.json()["models"]}
            if any(name not in installed and f"{name}:latest" not in installed for name in required):
                raise RuntimeError("Ollama model unavailable")


@contextmanager
def open_backend():
    config = load_settings()
    if not config.NEO4J_PASSWORD:
        raise RuntimeError("Set NEO4J_PASSWORD before starting the API.")
    llm = language_service(config)
    encoder = embedding_service(config)
    graph = Neo4jGraphStore(config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_PASSWORD)
    try:
        store = PassageStore(graph, encoder.space)
        yield Backend(graph, store, encoder, llm, config.DEFAULT_MODEL, ollama_host=config.OLLAMA_HOST)
    finally:
        graph.shutdown()
