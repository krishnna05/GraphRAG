"""Resolve inference providers only when a user submits a request."""
from ollama import Client

from app.config import Settings
from app.services.embeddings import Embeddings, OllamaEmbeddings
from app.services.groq_provider import GroqService
from app.services.llm import LanguageService, OllamaService
from app.services.minilm import load_minilm


def language_service(config: Settings) -> LanguageService:
    if config.LLM_PROVIDER == "groq":
        return GroqService(config.GROQ_API_KEY)
    return OllamaService(config.OLLAMA_HOST, headers=config.ollama_headers())


def embedding_service(config: Settings) -> Embeddings:
    if config.EMBEDDING_PROVIDER == "local":
        return load_minilm()
    return OllamaEmbeddings(Client(host=config.OLLAMA_HOST, timeout=60, headers=config.ollama_headers()))
