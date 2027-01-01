from itertools import pairwise
from unittest import TestCase
from unittest.mock import Mock

from app.ingestion.chunker import split_document
from app.services.embeddings import DIMENSIONS, embed


class IngestionTests(TestCase):
    def test_offsets_and_repeatability(self):
        text = "a sentence with spaces. " * 35 + "x" * 130
        chunks = split_document("doc", text, 50, 8)
        self.assertEqual(chunks, split_document("doc", text, 50, 8))
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))
        self.assertEqual(chunks[-1].end, len(text))
        for c in chunks:
            self.assertEqual(c.text, text[c.start:c.end])
            self.assertLessEqual(len(c.text), 50)
        for a, b in pairwise(chunks):
            self.assertEqual(a.end - b.start, 8)

    def test_invalid_input(self):
        for args in [("", "abc"), ("doc", " "), ("doc", "abc", 4, 4)]:
            with self.assertRaises(ValueError):
                split_document(*args)

    def test_batched_embeddings(self):
        client = Mock()
        client.embed.side_effect = lambda **kw: Mock(embeddings=[[1.] * DIMENSIONS for _ in kw["input"]])
        self.assertEqual(len(embed(client, ["text"] * 17)), 17)
        self.assertEqual(client.embed.call_count, 2)

    def test_invalid_embeddings(self):
        client = Mock()
        for result in ([], [[1.]], [[0.] * DIMENSIONS], [[float("nan")] * DIMENSIONS]):
            client.embed.return_value.embeddings = result
            with self.assertRaises(ValueError):
                embed(client, ["text"])
