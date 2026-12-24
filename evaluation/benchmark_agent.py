"""Run baseline /chat or new /agent/chat on the same synthetic corpus."""
import argparse
import json
import os
import time
from pathlib import Path
from uuid import uuid4

import httpx

from evaluation.agent_metrics import aggregate, score_agent_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["agent", "baseline"], default="agent")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("golden_agent.jsonl"))
    parser.add_argument("--review-output", type=Path,
                        help="Optional complete answers/citations for approved synthetic data only")
    args = parser.parse_args()
    base = os.getenv("BENCHMARK_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    cases = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    threads, rows, errors, reviews = {}, [], [], []
    endpoint = "/api/v1/agent/chat" if args.mode == "agent" else "/api/v1/chat"
    with httpx.Client(timeout=650, headers={"Authorization": f"Bearer {os.environ['BENCHMARK_TOKEN']}"}) as client:
        for case in cases:
            payload = {"question": case["question"], "top_k": 5, "use_cache": False}
            if args.mode == "agent":
                payload["thread_id"] = threads.setdefault(case["scenario"], str(uuid4()))
            start = time.perf_counter()
            try:
                response = client.post(base + endpoint, json=payload)
                response.raise_for_status()
                body = response.json()
                row = score_agent_case(case, body, args.mode)
            except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
                errors.append({"id":case["id"], "error":type(exc).__name__})
                continue
            row["latency_ms"] = round((time.perf_counter()-start)*1000, 2)
            rows.append(row)
            if args.review_output:
                reviews.append({"case":case, "result":body["chat"] if args.mode=="agent" else body,
                                "claim_supported":None, "answer_correct":None, "answer_relevant":None})
        # Clean evaluation memory; even on errors use the known client UUID.
        cleanup_errors = 0
        for thread in threads.values():
            try:
                response = client.delete(f"{base}/api/v1/agent/threads/{thread}")
                response.raise_for_status()
            except httpx.HTTPError:
                cleanup_errors += 1
    if args.review_output:
        with args.review_output.open("x", encoding="utf-8") as file:
            for entry in reviews:
                file.write(json.dumps(entry,ensure_ascii=False)+"\n")
    print(json.dumps({"mode":args.mode, **aggregate(rows,len(cases)),
                      "errors":errors,"cleanup_errors":cleanup_errors,"details":rows},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
