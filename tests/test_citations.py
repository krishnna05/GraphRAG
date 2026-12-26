import json
from unittest import TestCase
from unittest.mock import Mock

from app.services.citations import grounded_answer


class CitationTests(TestCase):
    def setUp(self):
        self.llm = Mock()
        self.refs = {
            "[2]": dict(name="chunk-a", sources=["Spec"], offset=30,
                        chunk="Hello. Alerts are enabled.", score=0.7),
            "[5]": dict(name="chunk-b", sources=["Workflow"], offset=0,
                        chunk="Only owners can disable alerts.", path=["Owner -> Alert"]),
        }
        self.claim = {"text": "Alerts are enabled.", "evidence": [{"id": 2, "quote": "Alerts are enabled."}]}

    def answer(self, claims, verdicts):
        self.llm.chat.side_effect = [json.dumps({"claims": claims}), json.dumps({"supported": verdicts})]
        return grounded_answer("question", "context", self.refs, self.llm, "model", [])

    def test_multiple_sources_and_repeated_reference(self):
        second = {"text": "Owners control enabled alerts.", "evidence": [
            *self.claim["evidence"], {"id": 5, "quote": "Only owners can disable alerts."}]}
        result = self.answer([self.claim, second], [True, True])
        self.assertEqual([s.citation_id for s in result.sources], [2, 2, 5])
        self.assertEqual(result.sources[0].start, 37)
        self.assertEqual(result.sources[1].claim_text, second["text"])
        self.assertEqual(result.sources[2].path_trace, ["Owner -> Alert"])
        self.assertTrue(result.content.endswith("[2] [5]"))
        self.assertEqual(self.llm.chat.call_count, 2)

    def test_reject_untrusted_evidence_before_review(self):
        for evidence in ([], [{"id": 3, "quote": "Hello"}], [{"id": True, "quote": "Hello"}],
                         [{"id": 2, "quote": "Alerts are disabled."}],
                         [{"id": 5, "quote": "Owner -> Alert"}], [{"id": 2, "quote": " "}]):
            with self.subTest(evidence=evidence):
                self.llm.reset_mock()
                result = self.answer([dict(self.claim, evidence=evidence)], [True])
                self.assertFalse(result.sources)
                self.assertEqual(self.llm.chat.call_count, 1)

    def test_wrong_verdict_shape_or_contradiction_abstains(self):
        claim = dict(self.claim, text="Alerts are disabled.")
        for verdict in ([False], ["true"], [1], [], [True, True]):
            result = self.answer([claim], verdict)
            self.assertFalse(result.sources)
            self.assertNotIn(claim["text"], result.content)

    def test_no_partial_answer_or_injected_labels(self):
        result = self.answer([self.claim, dict(self.claim, text="Unsupported [99]")], [True, True])
        self.assertFalse(result.sources)
        self.assertNotIn("[99]", result.content)

    def test_abstention_and_malformed_output(self):
        self.assertFalse(self.answer([], []).sources)
        self.llm.chat.side_effect = ["invalid JSON"]
        result = grounded_answer("q", "", self.refs, self.llm, "model", [])
        self.assertFalse(result.sources)
        self.assertNotIn("invalid JSON", result.content)
