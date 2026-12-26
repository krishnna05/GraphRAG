from unittest import TestCase
from unittest.mock import Mock

from app.retrieval.pipeline import run_attributed_graph_rag
from app.services.llm import _parse_json_object


class BaselineTests(TestCase):
    def test_cloud_json_wrapped_in_prose(self):
        result = _parse_json_object('Here is the result: {"nodes": []}', "test")
        self.assertEqual(result, {"nodes": []})

    def test_empty_graph_skips_generation(self):
        store, llm = Mock(), Mock()
        store.query_nodes_by_text.return_value = []
        result = run_attributed_graph_rag("missing", store, llm)
        self.assertFalse(result.sources)
        llm.answer.assert_not_called()
