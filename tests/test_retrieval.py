import json
import os
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from app.ingestion.pipeline import index_document
from app.models import GraphNode, GraphEdge
from app.retrieval.pipeline import run_attributed_graph_rag
from app.services.embeddings import DIMENSIONS, OllamaEmbeddings
from app.storage.neo4j_store import Neo4jGraphStore
from app.storage.passages import PassageStore


def response(quote, number=1):
    return json.dumps({"claims": [{"text": quote, "evidence": [{"id": number, "quote": quote}]}]})


class RetrievalTests(TestCase):
    def setUp(self):
        self.llm = Mock()
        self.llm.client.embed.return_value.embeddings = [[1.] * DIMENSIONS]
        self.graph = Mock(space=OllamaEmbeddings.space)
        self.encoder = OllamaEmbeddings(self.llm.client)

    def test_isolated_entity(self):
        self.graph.query_nodes_by_text.return_value = [
            dict(entity_key="task", name="Task", summary="An assigned item")
        ]
        self.graph.fetch_hops_context.return_value = []
        self.graph.fetch_passages.return_value = [
            dict(name="c", chunk="An assigned item", sources=["Task"], offset=0)
        ]
        self.llm.chat.side_effect = [response("An assigned item"), '{"supported":[true]}']
        run_attributed_graph_rag("Task", self.graph, self.llm)
        self.assertIn("An assigned item", self.llm.chat.call_args_list[0].args[1])

    @patch("app.retrieval.pipeline.PassageStore")
    def test_semantic_citations(self, store):
        store.return_value.search.return_value = [
            dict(name=text, chunk=text, offset=12, score=0.8, sources=["Doc"]) for text in ("one", "two")
        ]
        self.llm.chat.side_effect = [response("two", 2), '{"supported":[true]}']
        result = run_attributed_graph_rag("Question", self.graph, self.llm, embeddings=self.encoder)
        source, = result.sources
        self.assertEqual((source.citation_id, source.reference_text, source.score), (2, "two", 0.8))
        self.llm.chat.side_effect = [response("two", 99)]
        result = run_attributed_graph_rag("Question", self.graph, self.llm, embeddings=self.encoder)
        self.assertNotIn("[99]", result.content)

    def test_extraction_failure_does_not_write(self):
        self.llm.extract_graph_elements.side_effect = ValueError("bad extraction")
        with self.assertRaisesRegex(ValueError, "bad extraction"):
            index_document(self.graph, self.llm, "model", "Doc", "Example", embeddings=self.encoder)
        self.graph.save.assert_not_called()

    @skipUnless(os.getenv("TEST_NEO4J_URI"), "Requires a disposable Neo4j 2026.01+ instance")
    def test_live_vector_round_trip(self):
        graph = Neo4jGraphStore(os.environ["TEST_NEO4J_URI"], "neo4j", os.environ["TEST_NEO4J_PASSWORD"])
        self.addCleanup(graph.shutdown)
        store = PassageStore(graph)
        def node(key):
            return GraphNode(key, key, "CONCEPT", key, "Fixture", key)

        def link(a, b):
            return GraphEdge(a, b, a, b, "USES", "test", "Fixture")

        self.llm.extract_graph_elements.return_value = (
            [node("alpha"), node("bridge"), node("omega")],
            [link("alpha", "bridge"), link("bridge", "omega")],
        )
        for _ in range(2):
            index_document(store, self.llm, "model", "Fixture", "Test passage", embeddings=self.encoder)
        hits = store.search([1.] * DIMENSIONS)
        self.assertEqual(sum(h["chunk"] == "Test passage" for h in hits), 1)
        self.llm.extract_graph_elements.return_value = ([node("alpha")], [])
        index_document(store, self.llm, "model", "Start", "Zetaseed", embeddings=self.encoder)
        self.llm.extract_graph_elements.return_value = ([node("omega")], [])
        index_document(store, self.llm, "model", "End", "Final evidence", embeddings=self.encoder)
        seed, = store.fulltext('Zetaseed:* "')
        paths = store.expand([seed["name"]])
        end = next(row for row in paths if row["chunk"] == "Final evidence")
        self.assertEqual(end["path"], ["alpha -USES-> bridge", "bridge -USES-> omega"])
        self.llm.chat.side_effect = [response("Zetaseed"), '{"supported":[true]}']
        result = run_attributed_graph_rag(
            "Zetaseed", graph, self.llm, embeddings=self.encoder, hybrid=True
        )
        self.assertTrue(result.sources)
        self.assertIn("Graph path:", self.llm.chat.call_args_list[0].args[1])
        graph_only = PassageStore(graph, None)
        self.llm.extract_graph_elements.return_value = ([node("unique")], [])
        text = "Leading text. " * 30 + "Original evidence."
        index_document(graph_only, self.llm, "model", "Graph only", text)
        self.llm.chat.side_effect = [response("Original evidence."), '{"supported":[true]}']
        result = run_attributed_graph_rag("What does unique do?", graph, self.llm)
        source, = result.sources
        self.assertEqual(text[source.start:source.end], source.reference_text)
        self.assertEqual(source.doc_source, "Graph only")
        self.assertGreater(source.start, 250)
