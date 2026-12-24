import re
from typing import Any


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def score_case(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    answered = result["status"] == "answered"
    should_answer = case["answerable"]
    abstained = not answered
    text = normalized(result["answer"])
    groups = case.get("expected_phrase_groups", [])
    # Each group contains acceptable alternative spellings of one expected fact.
    phrase_pass = all(any(normalized(p) in text for p in group) for group in groups)
    forbidden_present = any(normalized(p) in text for p in case.get("forbidden_phrases", []))
    if should_answer:
        decision_correct = answered
        correctness_proxy = answered and phrase_pass and not forbidden_present
    else:
        # Operational failures must be counted separately from genuine abstention.
        decision_correct = abstained and result.get("abstention_reason") in (
            "no_context", "insufficient_evidence", "verification_failed",
        )
        correctness_proxy = decision_correct
    actual = {(c["filename"], c["page_number"]) for c in result["citations"]}
    expected = {(s["filename"], s.get("page_number")) for s in case.get("expected_sources", [])}
    relevant = len(actual & expected)
    markers = {int(n) for n in re.findall(r"\[(\d+)\]", result["answer"])}
    citation_numbers = [c["number"] for c in result["citations"]]
    citation_contract_ok = (
        markers == set(citation_numbers)
        and citation_numbers == list(range(1, len(citation_numbers) + 1))
        and all(c["start_offset"] >= 0 and
                c["end_offset"] - c["start_offset"] == len(c["quote"])
                for c in result["citations"])
        and (bool(citation_numbers) if answered else not citation_numbers)
    )
    return {
        "answerable": should_answer, "answered": answered,
        "decision_correct": decision_correct,
        "correctness_proxy": correctness_proxy,
        "citation_contract_ok": citation_contract_ok,
        "source_precision": relevant / len(actual) if actual else None,
        "source_recall": relevant / len(expected) if expected else None,
        "abstention_reason": result.get("abstention_reason"),
    }
