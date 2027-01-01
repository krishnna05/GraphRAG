from collections import Counter
import json
from math import log2
from pathlib import Path
from unittest import TestCase

from evaluation.dataset import CHAINS, cases
from evaluation.metrics import score, summarize


class EvaluationTests(TestCase):
    def test_saved_benchmark_summaries(self):
        results = Path(__file__).resolve().parents[1] / "evaluation" / "results"
        for filename in ("dev_before.json", "dev.json", "test.json"):
            with self.subTest(report=filename):
                report = json.loads((results / filename).read_text(encoding="utf-8"))
                expected = {
                    mode: summarize(rows, report["cutoff"])
                    for mode, rows in report["results"].items()
                }
                self.assertEqual(report["summary"], expected)

    def test_dataset_integrity(self):
        rows = list(cases())
        self.assertEqual(len({q.question for q in rows}), 100)
        self.assertEqual(Counter(q.split for q in rows), {"dev": 20, "test": 80})
        self.assertEqual(sum(not q.relevant for q in rows), 15)
        docs = {f"{topic}-{i}" for topic in CHAINS for i in range(1, 6)}
        labels = {s: {d for q in rows if q.split == s for d in q.relevant} for s in ("dev", "test")}
        self.assertFalse(labels["dev"] & labels["test"])
        self.assertEqual(labels["dev"] | labels["test"], docs)

    def test_rank_and_cutoff(self):
        result = score(["x", "a", "a", "b"], ["a", "b"], 3)
        self.assertEqual(result["recall"], .5)
        self.assertEqual(result["precision"], 1 / 3)
        self.assertEqual(result["mrr"], .5)
        self.assertEqual(result["all_evidence"], 0)
        self.assertAlmostEqual(result["ndcg"], (1 / log2(3)) / (1 + 1 / log2(3)))

    def test_empty_and_perfect(self):
        self.assertFalse(any(score([], ["a"]).values()))
        self.assertEqual(score(["b", "a"], ["a", "b"])["ndcg"], 1)
        with self.assertRaises(ValueError):
            score(["a"], [])

    def test_negative_controls_do_not_dilute_recall(self):
        rows = [dict(gold=["x"], ranked=["x"], ms=[1, 2]),
                dict(gold=[], ranked=["x"], ms=[3, 4])]
        stats = summarize(rows)
        self.assertEqual(stats["recall"], 1)
        self.assertEqual(stats["negative_with_hits"], 1)
        self.assertEqual(stats["p95_ms"], 4)
        self.assertNotIn("recall", summarize(rows[1:]))

    def test_comparison_rejects_label_drift(self):
        from evaluation.compare import compare

        base = dict(dataset_sha256="same", split="dev", cutoff=5)
        row = dict(question="q", gold=["doc"], ranked=["doc"], ms=[1])
        before = dict(base, results={"vector": [row]})
        after = dict(base, results={"vector": [dict(row, ranked=[])]})
        self.assertEqual(compare(before, after)["vector"]["recall"], -1)
        with self.assertRaises(ValueError):
            compare(before, dict(after, split="test"))
        with self.assertRaises(ValueError):
            compare(before, dict(base, results={"vector": [dict(row, gold=["other"])]}))
