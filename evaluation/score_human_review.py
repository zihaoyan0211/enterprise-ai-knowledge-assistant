"""Score completed human-review JSONL (only reviewed rows; reports coverage)."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.path.read_text().splitlines() if line.strip()]
    correctness, relevance, claims = [], [], []
    for row in rows:
        for key, target in [("answer_correct", correctness), ("answer_relevant", relevance)]:
            value = row.get(key)
            if type(value) is bool:
                target.append(value)
            elif value is not None:
                raise ValueError(f"{key} must be true, false, or null")
        supported = row.get("claim_supported")
        if supported is not None:
            if not isinstance(supported, list) or any(type(v) is not bool for v in supported):
                raise ValueError("claim_supported must be a list of booleans or null")
            if row["result"]["status"] == "abstained" and supported:
                raise ValueError("An abstention has no factual claims")
            if row["result"]["status"] == "answered" and not supported:
                raise ValueError("Annotate each claim in an answered result")
            claims.extend(supported)
    def rate(values):
        return sum(values) / len(values) if values else None
    print(json.dumps({
        "total_review_items": len(rows),
        "answer_correctness": rate(correctness), "correctness_reviewed": len(correctness),
        "answer_relevance": rate(relevance), "relevance_reviewed": len(relevance),
        "claim_faithfulness": rate(claims), "claims_reviewed": len(claims),
    }, indent=2))


if __name__ == "__main__":
    main()
