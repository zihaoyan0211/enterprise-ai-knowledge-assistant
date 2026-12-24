import argparse
import json
import os
import time
from pathlib import Path
from statistics import mean

import httpx

from evaluation.generation_metrics import score_case


def average(rows, key):
    data = [r[key] for r in rows if r.get(key) is not None]
    return round(mean(data), 4) if data else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-output", type=Path,
                        help="Optional JSONL for human review; synthetic/approved corpus only")
    args = parser.parse_args()
    token = os.environ["BENCHMARK_TOKEN"]
    base = os.getenv("BENCHMARK_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    path = Path(__file__).with_name("golden_generation.jsonl")
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows, failures, review = [], [], []
    with httpx.Client(timeout=180, headers={"Authorization": f"Bearer {token}"}) as client:
        for case in cases:
            start = time.perf_counter()
            try:
                response = client.post(f"{base}/api/v1/chat", json={
                    "question": case["question"], "top_k": 5, "use_cache": False,
                })
                response.raise_for_status()
                result = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                failures.append({"id": case["id"], "error": type(exc).__name__})
                continue
            row = score_case(case, result)
            row.update(id=case["id"], latency_ms=(time.perf_counter()-start)*1000,
                       input_tokens=result["usage"]["input_tokens"],
                       output_tokens=result["usage"]["output_tokens"],
                       verification_performed=result["verification_performed"],
                       model=result["llm_model"], prompt_version=result["prompt_version"])
            rows.append(row)
            if args.review_output:
                review.append({"case": case, "result": result,
                               "claim_supported": None,
                               "answer_correct": None,
                               "answer_relevant": None})
    # Count HTTP failures as unsuccessful for end-to-end metrics.
    n = len(cases)
    abstentions = sum(not r["answered"] for r in rows)
    correct_abstentions = sum(not r["answerable"] and r["decision_correct"] for r in rows)
    unanswerable = sum(not case["answerable"] for case in cases)
    if args.review_output:
        with args.review_output.open("x", encoding="utf-8") as f:
            for entry in review:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps({
        "cases": n, "completed": len(rows), "errors": failures,
        "answer_decision_accuracy": sum(r["decision_correct"] for r in rows) / n,
        "answer_correctness_proxy": sum(r["correctness_proxy"] for r in rows) / n,
        "abstention_precision": correct_abstentions / abstentions if abstentions else None,
        "abstention_recall": correct_abstentions / unanswerable if unanswerable else None,
        "citation_contract_rate": average(rows, "citation_contract_ok"),
        "mean_labeled_source_precision": average(rows, "source_precision"),
        "mean_labeled_source_recall": average(rows, "source_recall"),
        "mean_latency_ms": average(rows, "latency_ms"),
        "mean_input_tokens": average(rows, "input_tokens"),
        "mean_output_tokens": average(rows, "output_tokens"),
        "cases_detail": rows,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
