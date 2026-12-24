import unittest
from evaluation.generation_metrics import score_case


class TestGenerationMetrics(unittest.TestCase):
    def test_correct_with_citation(self):
        case = {"answerable": True, "expected_phrase_groups": [["15 days"]],
                "expected_sources": [{"filename": "handbook.pdf", "page_number": 1}]}
        result = {"status": "answered", "answer": "15 days [1]",
                  "citations": [{"filename": "handbook.pdf", "page_number": 1,
                                 "number": 1, "quote": "15 days",
                                 "start_offset": 0, "end_offset": 7}]}
        score = score_case(case, result)
        self.assertTrue(score["correctness_proxy"])
        self.assertTrue(score["citation_contract_ok"])
        self.assertEqual(score["source_precision"], 1)

    def test_missing_evidence(self):
        result = {"status": "abstained", "answer": "Not enough evidence",
                  "citations": [], "abstention_reason": "insufficient_evidence"}
        self.assertTrue(score_case({"answerable": False}, result)["decision_correct"])
        self.assertFalse(score_case({"answerable": True}, result)["decision_correct"])

    def test_operational_abstention_not_correct(self):
        result = {"status": "abstained", "answer": "No answer", "citations": [],
                  "abstention_reason": "budget_exceeded"}
        self.assertFalse(score_case({"answerable": False}, result)["decision_correct"])
