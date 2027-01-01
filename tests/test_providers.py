import os
from unittest import TestCase, skipUnless
from unittest.mock import MagicMock, patch

import httpx
import numpy as np

from app.services.embeddings import Space
from app.services.groq_provider import GroqService
from app.services.minilm import load_minilm
from app.storage.passages import PassageStore


class ProviderTests(TestCase):
    def test_graph_only_store_rejects_embedding_queries(self):
        store = PassageStore(MagicMock(), None)
        for method, argument in [(store.search, [1.0]), (store.fulltext, "query"),
                                 (store.expand, ["seed"])]:
            with self.subTest(method=method.__name__), self.assertRaisesRegex(ValueError, "embedding space"):
                method(argument)

    def test_missing_key(self):
        with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
            GroqService(" ")

    @patch("app.services.groq_provider.httpx.post")
    def test_groq_extraction_and_answer(self, post):
        service = GroqService("test-only")
        model = "openai/gpt-oss-20b"
        post.return_value = httpx.Response(200, json={
            "choices": [{"message": {"content": '{"nodes":[{"name":"TaskBoard"}],"edges":[]}'}}]
        })
        nodes, edges = service.extract_graph_elements("TaskBoard", "demo", model)
        self.assertEqual(nodes[0].entity_key, "taskboard")
        self.assertEqual(edges, [])
        self.assertEqual(post.call_args.kwargs["json"]["response_format"]["type"], "json_object")
        post.return_value = httpx.Response(200, json={"choices": [{"message": {"content": "Answer [1]"}}]})
        self.assertEqual(service.answer(model, "question"), "Answer [1]")
        self.assertNotIn("response_format", post.call_args.kwargs["json"])

    @patch("app.services.groq_provider.httpx.post")
    def test_no_retry_or_error_body_disclosure(self, post):
        for status in (401, 429, 500):
            post.reset_mock()
            post.return_value = httpx.Response(status, text="sensitive")
            with self.assertRaises(RuntimeError) as error:
                GroqService("fake").answer("model", "question")
            self.assertNotIn("sensitive", str(error.exception))
            post.assert_called_once()

    def test_isolated_vector_indexes(self):
        for space in Space:
            graph = MagicMock()
            store = PassageStore(graph, space)
            session = graph.db_driver.session.return_value.__enter__.return_value
            schema = next(call.args[0] for call in session.run.call_args_list if "CREATE VECTOR" in call.args[0])
            self.assertIn(f"ON c.{space.field} ", schema)
            self.assertIn(str(space.dimensions), schema)
            store.search([1.] * space.dimensions)
            self.assertIn(f"VECTOR INDEX {space.index} ", session.run.call_args.args[0])
            with self.assertRaises(ValueError):
                store.search([1.])

    @skipUnless(os.getenv("TEST_MINILM"), "Requires cached MiniLM or Hugging Face access")
    def test_cpu_inference(self):
        encoder = load_minilm()
        passages = ["A cat is sleeping", "A kitten takes a nap", "A database query runs"]
        a, b, c = encoder.encode(passages)
        self.assertEqual(len(a), 384)
        self.assertAlmostEqual(np.linalg.norm(a), 1.0)
        self.assertGreater(np.dot(a, b), np.dot(a, c))
        np.testing.assert_allclose(a, encoder.encode(passages[:1])[0], atol=1e-5)
        text = "TaskBoard notifies the assignee. " * 120
        with self.assertRaises(ValueError):
            encoder.encode([text])
        chunks = encoder.split("Doc", text)
        self.assertEqual(chunks[-1].end, len(text))
        self.assertEqual(len(encoder.encode([c.text for c in chunks])), len(chunks))
