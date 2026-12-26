from unittest import TestCase
from unittest.mock import Mock

from app.retrieval.context import build_context
from app.retrieval.hybrid import fuse, retrieve


class HybridTests(TestCase):
    def test_semantic_rank_breaks_equal_fusion_scores(self):
        a, b = {"name": "a"}, {"name": "b"}
        hits = fuse(vector=[b, a], text=[a, b])
        self.assertEqual(hits[0]["rrf"], hits[1]["rrf"])
        self.assertEqual(hits[0]["name"], "b")

    def test_duplicate_votes_and_ties(self):
        a, b, c = ({"name": key} for key in "abc")
        result = fuse(vector=[a, a, b], text=[c, b])
        self.assertEqual([r["name"] for r in result], ["b", "a", "c"])
        self.assertAlmostEqual(result[0]["rrf"], 2 / 62)
        self.assertNotIn("rrf", b)

    def test_merge_path_without_losing_similarity(self):
        store = Mock()
        store.search.return_value = [dict(name="A", score=0.7)]
        store.fulltext.return_value = [dict(name="B", relevance=4)]
        store.expand.return_value = [dict(name="A", path=["B -> A"])]
        hits, _ = retrieve(store, "q", [1.])
        store.expand.assert_called_once_with(["A", "B"], limit=20)
        self.assertEqual(hits[0]["score"], 0.7)
        self.assertEqual(hits[0]["path"], ["B -> A"])

    def test_no_seeds(self):
        store = Mock()
        store.search.return_value = store.fulltext.return_value = []
        self.assertEqual(retrieve(store, "q", [1.])[0], [])
        store.expand.assert_not_called()

    def test_utf8_limit_and_contiguous_citations(self):
        rows = [dict(chunk=x, offset=i) for i, x in enumerate(["é", "é", "oversized", "b", "c"])]
        text, refs = build_context(rows, max_bytes=12)
        self.assertEqual(text, "[1] é\n[2] b")
        self.assertEqual(refs["[2]"]["offset"], 3)
        self.assertEqual(build_context(rows, max_bytes=4), ("", {}))
