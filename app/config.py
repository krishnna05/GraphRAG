"""Shared runtime settings. Only the frontend supplies Streamlit secrets."""
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Settings:
    NEO4J_URI: str
    NEO4J_USER: str
    NEO4J_PASSWORD: str = field(repr=False)
    OLLAMA_HOST: str
    OLLAMA_API_KEY: str = field(repr=False)
    GROQ_API_KEY: str = field(repr=False)
    LLM_PROVIDER: str
    EMBEDDING_PROVIDER: str
    DEFAULT_MODEL: str
    DEMO_MODEL: str

    @property
    def AVAILABLE_MODELS(self) -> tuple[str, ...]:
        if self.LLM_PROVIDER == "groq" or self.OLLAMA_HOST == "https://ollama.com":
            return (self.DEFAULT_MODEL,)
        return tuple(dict.fromkeys((self.DEFAULT_MODEL, "llama3.2", "mistral", "phi3")))

    def ollama_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.OLLAMA_API_KEY}"} if self.OLLAMA_API_KEY else {}


def _endpoint(name: str, value: str, default: str, schemes: tuple[str, ...]) -> str:
    value = value.strip().rstrip("/")
    if not value or value.startswith("/"):
        return default
    if "://" not in value:
        value = f"{schemes[0]}://{value}"
    try:
        url = urlsplit(value)
        if url.hostname in {"0.0.0.0", "::"}:
            return default
        if (url.scheme not in schemes or not url.hostname or url.username is not None
                or url.port == 0 or any(c.isspace() for c in value)):
            raise ValueError
    except ValueError:
        raise ValueError(f"Invalid {name} endpoint.") from None
    return value


def load_settings(*, env: Mapping[str, str] | None = None,
                  secrets: Mapping[str, object] | None = None) -> Settings:
    env = os.environ if env is None else env

    def get(name: str, default: str = "") -> str:
        value: object = env.get(name)
        if not value and secrets is not None:
            value = secrets.get(name)
        return str(value or default)

    docker = os.path.exists("/.dockerenv") or get("IS_DOCKER").lower() in {"1", "true", "yes"}
    neo4j = "bolt://neo4j:7687" if docker else "bolt://localhost:7687"
    ollama = "http://ollama:11434" if docker else "http://localhost:11435"
    host = _endpoint("OLLAMA_HOST", get("OLLAMA_HOST"), ollama, ("http", "https"))
    provider = get("LLM_PROVIDER", "ollama").strip().lower()
    encoder = get("EMBEDDING_PROVIDER", "local" if provider == "groq" else "ollama").strip().lower()
    if provider not in {"groq", "ollama"}:
        raise ValueError("LLM_PROVIDER must be groq or ollama.")
    if encoder not in {"local", "ollama"}:
        raise ValueError("EMBEDDING_PROVIDER must be local or ollama.")

    groq_model = get("GROQ_MODEL", "openai/gpt-oss-20b")
    ollama_model = get("OLLAMA_MODEL", "gemma4:31b" if host == "https://ollama.com" else "llama3.2")
    return Settings(
        NEO4J_URI=_endpoint("NEO4J_URI", get("NEO4J_URI"), neo4j,
                            ("bolt", "bolt+s", "bolt+ssc", "neo4j", "neo4j+s", "neo4j+ssc")),
        NEO4J_USER=get("NEO4J_USER", "neo4j"),
        NEO4J_PASSWORD=get("NEO4J_PASSWORD"),
        OLLAMA_HOST=host,
        OLLAMA_API_KEY=get("OLLAMA_API_KEY").strip(),
        GROQ_API_KEY=get("GROQ_API_KEY").strip(),
        LLM_PROVIDER=provider,
        EMBEDDING_PROVIDER=encoder,
        DEFAULT_MODEL=groq_model if provider == "groq" else ollama_model,
        DEMO_MODEL=groq_model,
    )
