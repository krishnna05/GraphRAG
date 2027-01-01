from unittest import TestCase
from unittest.mock import Mock, patch

from app.api.backend import Backend, open_backend
from app.config import load_settings
from app.services.embeddings import OllamaEmbeddings, Space
from app.services.llm import OllamaService


class BackendTests(TestCase):
    @patch("app.api.backend.httpx.get")
    def test_readiness_requires_both_local_models(self, get):
        graph = Mock()
        backend = Backend(graph, Mock(), OllamaEmbeddings(Mock()), Mock(spec=OllamaService),
                          "llama3.2", ollama_host="http://localhost:11435")
        installed = [{"name": "llama3.2:latest"}]
        get.return_value.json.return_value = {"models": installed}
        with self.assertRaisesRegex(RuntimeError, "model unavailable"):
            backend.check()
        installed.append({"name": Space.OLLAMA.model})
        backend.check()
        graph.db_driver.verify_connectivity.assert_called()
        get.assert_called_with("http://localhost:11435/api/tags", timeout=3)

    @patch("app.api.backend.load_settings", return_value=load_settings(env={}))
    def test_missing_password_stops_startup(self, _settings):
        with self.assertRaisesRegex(RuntimeError, "NEO4J_PASSWORD"), open_backend():
            self.fail("Backend started without a password")

    @patch("app.api.backend.language_service")
    @patch("app.api.backend.embedding_service")
    @patch("app.api.backend.Neo4jGraphStore")
    @patch("app.api.backend.PassageStore", side_effect=RuntimeError("index failed"))
    def test_index_failure_closes_graph(self, _store, graph, _encoder, _llm):
        settings = load_settings(env={"NEO4J_PASSWORD": "test-only"})
        with patch("app.api.backend.load_settings", return_value=settings):
            with self.assertRaisesRegex(RuntimeError, "index failed"), open_backend():
                self.fail("Backend started without an index")
        graph.return_value.shutdown.assert_called_once()
