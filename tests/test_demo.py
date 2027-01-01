import os
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from app.config import load_settings
from app.demo.aura import connect, read_links, seed
from app.demo.corpus import EXAMPLES, LINKS, TEXTS
from app.demo.runtime import Budget, answer


class DemoTests(TestCase):
    def test_admin_opens_without_external_services(self):
        settings = load_settings(env={"OLLAMA_MODEL": "custom-model"})
        with patch("frontend.ui.ui_settings", return_value=settings):
            page = AppTest.from_file("../ui.py").run(timeout=30)
            self.assertFalse(page.exception)
            self.assertEqual(page.sidebar.selectbox[0].value, "custom-model")
            self.assertEqual(len(page.tabs), 3)

    @patch("app.demo.runtime.load_minilm")
    def test_offline_examples(self, encoder):
        service = Mock()
        for question in EXAMPLES:
            _, result, hits = answer(question, LINKS, service)
            self.assertTrue(result.sources)
            for source in result.sources:
                chunk = hits[source.citation_id - 1]["chunk"]
                self.assertEqual(chunk[source.start:source.end], source.reference_text)
                self.assertIn(chunk, TEXTS)
        encoder.assert_not_called()
        service.chat.assert_not_called()

    @patch("app.demo.runtime.load_minilm", side_effect=OSError("unavailable"))
    def test_provider_outage_and_limit(self, encoder):
        service = Mock()
        service.chat.side_effect = RuntimeError("private details")
        budget = Budget()
        status, result, hits = answer("project deadline", LINKS, service, budget=budget)
        self.assertIn("unavailable", status)
        self.assertNotIn("private", str(result))
        self.assertTrue(hits)
        self.assertIn("limit", answer("deadline", LINKS, service, budget=budget)[0])
        service.chat.assert_called_once()
        with self.assertRaises(ValueError):
            answer("x" * 241, LINKS)

    def test_public_controls(self):
        with patch("frontend.demo.ui_settings", return_value=load_settings(env={})):
            page = AppTest.from_file("../demo.py").run(timeout=30)
            self.assertFalse(page.exception)
            self.assertEqual(len(page.expander), 7)
            self.assertFalse(page.text_input)
            self.assertFalse(page.button)
            page.radio[0].set_value("Ask your own question").run()
            with patch("app.demo.runtime.load_minilm", side_effect=OSError()):
                page.text_input[0].set_value("project deadline")
                page.button[0].click().run()
                self.assertFalse(page.exception)
                self.assertTrue(page.expander)

    @skipUnless(os.getenv("TEST_NEO4J_URI"), "Requires a disposable database")
    def test_demo_graph(self):
        with connect(os.environ["TEST_NEO4J_URI"], "neo4j", os.environ["TEST_NEO4J_PASSWORD"]) as driver:
            seed(driver)
            seed(driver)
            self.assertEqual(sorted(read_links(driver)), sorted(LINKS))
