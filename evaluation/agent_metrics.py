from statistics import mean

from evaluation.generation_metrics import score_case


def score_agent_case(case: dict, body: dict, mode: str) -> dict:
    chat = body["chat"] if mode == "agent" else body
    row = score_case(case, chat)
    usage = body["total_usage"] if mode == "agent" else chat["usage"]
    row.update(
        id=case["id"], expected_intent=case.get("expected_intent"),
        model=chat["llm_model"], prompt_version=chat["prompt_version"],
        input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
        llm_calls=usage["calls"],
    )
    if mode == "agent":
        row.update(intent=body["intent"], classification_correct=(
            body["intent"] == case.get("expected_intent")
        ), rounds=body["retrieval_rounds"], tool_calls=body["tool_calls"],
            stop_reason=body["stop_reason"])
    return row


def average(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return mean(values) if values else None


def aggregate(rows: list[dict], total: int) -> dict:
    if total <= 0:
        raise ValueError("Empty dataset")
    retried = [row for row in rows if row.get("rounds", 0) > 1]
    return {
        "cases": total, "completed": len(rows), "request_failures": total-len(rows),
        "decision_accuracy": sum(row["decision_correct"] for row in rows)/total,
        "correctness_proxy": sum(row["correctness_proxy"] for row in rows)/total,
        "citation_contract_rate_completed": average(rows,"citation_contract_ok"),
        "labeled_source_precision_completed": average(rows,"source_precision"),
        "labeled_source_recall_completed": average(rows,"source_recall"),
        "classification_accuracy_completed": average(rows,"classification_correct"),
        "mean_rounds": average(rows,"rounds"),
        "max_rounds_observed": max((row["rounds"] for row in rows if "rounds" in row), default=None),
        "mean_tool_calls": average(rows,"tool_calls"),
        "retried_cases": len(retried),
        "retry_correctness_proxy": average(retried,"correctness_proxy"),
        "mean_llm_calls": average(rows,"llm_calls"),
        "mean_latency_ms": average(rows,"latency_ms"),
        "mean_input_tokens": average(rows,"input_tokens"),
        "mean_output_tokens": average(rows,"output_tokens"),
    }
