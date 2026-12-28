from contextlib import nullcontext
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.api.backend import Backend
from app.api.jobs import Jobs
from app.api.main import create_app
from app.models import AttributedAnswer
from app.services.minilm import load_minilm
from app.storage.neo4j_store import Neo4jGraphStore
from app.storage.passages import PassageStore


def wait_for_job(client, job_id):
    deadline = monotonic() + 20
    while monotonic() < deadline:
        response = client.get("/v1/jobs/" + job_id)
        response.raise_for_status()
        if response.json()["state"] in ("succeeded", "failed"):
            return response.json()
        sleep(.05)
    raise AssertionError("Ingestion timed out")


class ApiTests(TestCase):
    def setUp(self):
        self.key = "test-only-" * 5
        self.enterContext(patch.dict(os.environ, GRAPHRAG_API_KEY=self.key))
        self.path = Path(self.enterContext(TemporaryDirectory())) / "jobs.db"
        self.backend = Mock()
        self.backend.ingest.return_value = 1

    def client(self):
        api = create_app(lambda: nullcontext(self.backend), self.path)
        return TestClient(api, headers={"Authorization": "Bearer " + self.key})

    def test_missing_configuration_fails_closed(self):
        with patch.dict(os.environ, GRAPHRAG_API_KEY=""):
            with self.assertRaises(RuntimeError):
                with self.client():
                    pass

    def test_validation_auth_and_privacy(self):
        with self.client() as client:
            for endpoint in ("query", "retrieve", "documents"):
                r = client.post("/v1/" + endpoint, json={}, headers={"Authorization": "Bearer invalid"})
                self.assertEqual(r.status_code, 401)
            self.assertEqual(client.get("/v1/jobs/missing", headers={"Authorization": ""}).status_code, 401)
            self.assertEqual(client.get("/v1/jobs/missing").status_code, 404)
            for data in [{"question": "  "}, {"question": "secret", "mode": "bad"},
                         {"question": "secret", "unexpected": 1}]:
                r = client.post("/v1/query", json=data)
                self.assertEqual(r.status_code, 422)
                self.assertNotIn("secret", r.text)
            self.assertEqual(client.post("/v1/documents", content=b"x" * 530000).status_code, 413)

    def test_health_and_sanitized_failure(self):
        with self.client() as client:
            self.assertEqual(client.get("/health/ready").status_code, 200)
            self.backend.check.side_effect = RuntimeError("private")
            self.assertEqual(client.get("/health/live").status_code, 200)
            r = client.get("/health/ready")
            self.assertEqual(r.status_code, 503)
            self.assertNotIn("private", r.text)
            self.assertIn("x-request-id", r.headers)

    def test_queue_limits_and_restart(self):
        gate = Event()
        self.backend.ingest.side_effect = lambda *_: int(gate.wait(8))
        with self.client() as client:
            client.app.state.jobs.capacity = 1
            try:
                doc = {"name": "Doc", "text": " Contents"}
                r = client.post("/v1/documents", json=doc)
                self.assertEqual(r.status_code, 202)
                job = r.json()["id"]
                self.assertEqual(client.post("/v1/documents", json=doc).json()["id"], job)
                self.assertEqual(client.post("/v1/documents", json=dict(doc, text="Different")).status_code, 429)
            finally:
                gate.set()
            self.assertEqual(wait_for_job(client, job)["state"], "succeeded")
        with self.client() as client:
            self.assertEqual(wait_for_job(client, job)["chunks"], 1)
        self.backend.ingest.assert_called_once_with("Doc", " Contents")

    def test_interrupted_job_is_recovered(self):
        jobs = Jobs(self.path, self.backend.ingest)
        with jobs.running():
            pass
        job = jobs.submit("Doc", "Text")
        with jobs._db() as db:
            db.execute("UPDATE jobs SET state='running'")
        with self.client() as client:
            self.assertEqual(wait_for_job(client, job)["state"], "succeeded")
        with jobs._db() as db:
            self.assertIsNone(db.execute("SELECT body FROM jobs").fetchone()[0])

    def test_failed_ingestion(self):
        self.backend.ingest.side_effect = RuntimeError("private")
        with self.client() as client:
            job = client.post("/v1/documents", json={"name": "Doc", "text": "secret"}).json()["id"]
            result = wait_for_job(client, job)
            self.assertEqual(result["state"], "failed")
            self.assertNotIn("private", str(result))

    def test_answer_contract(self):
        self.backend.answer.return_value = AttributedAnswer("Unsupported", [], [])
        with self.client() as client:
            r = client.post("/v1/query", json={"question": "Test?"})
            self.assertEqual(r.json()["sources"], [])
            self.backend.answer.assert_called_once_with("Test?", "vector")

    @skipUnless(os.getenv("TEST_NEO4J_URI") and os.getenv("TEST_MINILM"), "Disposable Neo4j and MiniLM required")
    def test_real_ingestion_and_retrieval(self):
        graph = Neo4jGraphStore(os.environ["TEST_NEO4J_URI"], "neo4j", os.environ["TEST_NEO4J_PASSWORD"])
        self.addCleanup(graph.shutdown)
        encoder = load_minilm()
        llm = Mock()
        llm.extract_graph_elements.return_value = ([], [])
        llm.chat.side_effect = [
            '{"claims":[{"text":"Puffins fly.","evidence":[{"id":1,"quote":"Puffins fly."}]}]}',
            '{"supported":[true]}',
        ]
        self.backend = Backend(graph, PassageStore(graph, encoder.space), encoder, llm, "test")
        with self.client() as client:
            job = client.post("/v1/documents", json={"name": "Birds", "text": "Puffins fly."}).json()["id"]
            self.assertEqual(wait_for_job(client, job)["state"], "succeeded")
            for mode in ("vector", "fulltext", "hybrid"):
                result = client.post("/v1/retrieve", json={"question": "Puffins", "mode": mode})
                self.assertEqual(result.json()["passages"][0]["chunk"], "Puffins fly.")
            answer = client.post("/v1/query", json={"question": "Puffins"})
            self.assertEqual(answer.json()["sources"][0]["doc_source"], "Birds")
