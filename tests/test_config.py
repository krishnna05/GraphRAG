from unittest import TestCase
from unittest.mock import patch

from app.config import load_settings


class SettingsTests(TestCase):
    @patch("app.config.os.path.exists", return_value=False)
    def test_local_and_container_defaults(self, _exists):
        local = load_settings(env={})
        self.assertEqual(local.OLLAMA_HOST, "http://localhost:11435")
        self.assertEqual(local.NEO4J_URI, "bolt://localhost:7687")
        docker = load_settings(env={"IS_DOCKER": "true"})
        self.assertEqual(docker.OLLAMA_HOST, "http://ollama:11434")
        self.assertEqual(docker.NEO4J_URI, "bolt://neo4j:7687")

    def test_environment_overrides_secrets_and_empty_values_fall_back(self):
        settings = load_settings(
            env={"LLM_PROVIDER": "Groq", "EMBEDDING_PROVIDER": "", "GROQ_API_KEY": "private-key"},
            secrets={"LLM_PROVIDER": "ollama", "NEO4J_PASSWORD": "private-password"},
        )
        self.assertEqual(settings.EMBEDDING_PROVIDER, "local")
        self.assertEqual(settings.NEO4J_PASSWORD, "private-password")
        self.assertEqual(settings.AVAILABLE_MODELS, (settings.DEMO_MODEL,))
        self.assertNotIn("private-", repr(settings))

    def test_custom_model_and_endpoints(self):
        settings = load_settings(env={
            "OLLAMA_MODEL": "custom", "OLLAMA_HOST": "localhost:11434/",
            "NEO4J_URI": "neo4j+s://db.example.com",
        })
        self.assertEqual(settings.AVAILABLE_MODELS[0], "custom")
        self.assertEqual(settings.OLLAMA_HOST, "http://localhost:11434")
        self.assertEqual(settings.NEO4J_URI, "neo4j+s://db.example.com")

    def test_invalid_configuration_fails_early(self):
        for key, value in [
            ("LLM_PROVIDER", "unsupported"), ("EMBEDDING_PROVIDER", "unsupported"),
            ("OLLAMA_HOST", "bolt://localhost"), ("NEO4J_URI", "http://localhost"),
            ("NEO4J_URI", "bolt://localhost:99999"),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                load_settings(env={key: value})
