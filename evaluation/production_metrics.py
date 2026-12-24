"""Exact finite-sample statistics for benchmark JSON; no histogram approximation."""
import math
from statistics import mean
from collections import Counter


def nearest_rank(values, q: float):
    if not 0 < q <= 1:
        raise ValueError("quantile must be in (0,1]")
    numbers = sorted(float(v) for v in values if v is not None)
    if any(not math.isfinite(v) or v < 0 for v in numbers):
        raise ValueError("Invalid measurement")
    if not numbers:
        return None
    return numbers[math.ceil(q*len(numbers))-1]


def distribution(values):
    vals = [v for v in values if v is not None]
    return {"n":len(vals), "mean":mean(vals) if vals else None,
            **{f"p{int(q*100)}":nearest_rank(vals,q) for q in (.5,.95,.99)},
            "max":max(vals,default=None)}


def summarize(rows, wall_seconds, prices=None):
    """All declared cases denominator; no successful-sample survivorship in quality."""
    if wall_seconds <= 0 or not rows:
        raise ValueError("Nonempty workload and positive elapsed time required")
    ok = [r for r in rows if r["outcome"]=="ok"]
    attempted = [r for r in rows if r.get("elapsed_ms") is not None]
    failed = [r for r in attempted if r["outcome"]!="ok"]
    n = len(rows)
    scenarios = {}
    for r in rows:
        scenarios.setdefault((r["repeat"],r["scenario"]),[]).append(r)
    correct = lambda row: row.get("correctness_proxy",False) and row.get("citation_contract_ok",False)
    def avg(key):
        values=[r[key] for r in ok if r.get(key) is not None]
        return mean(values) if values else None
    abstained=[r for r in ok if not r.get("answered",False)]
    true_abstentions=sum(not r.get("answerable",True) for r in abstained)
    needs_abstention=sum(r.get("answerable") is False for r in rows)
    inputs = sum(r.get("input_tokens",0) for r in ok)
    outputs = sum(r.get("output_tokens",0) for r in ok)
    return {
        "declared_cases":n, "attempted_turns":len(attempted), "completed":len(ok),
        "noncompletion_rate":(n-len(ok))/n,
        "attempt_error_rate":len(failed)/len(attempted) if attempted else None,
        "outcomes":dict(Counter(r["outcome"] for r in rows)),
        "success_latency_ms":{k:distribution(r.get(k) for r in ok) for k in
                             ("elapsed_ms","first_progress_ms","first_delta_ms","final_ms","graph_ms")},
        "failed_attempt_latency_ms":distribution(r["elapsed_ms"] for r in failed),
        "wall_seconds_including_setup_cleanup":wall_seconds,
        "attempts_per_second":len(attempted)/wall_seconds,
        "completed_per_second":len(ok)/wall_seconds,
        "quality_pass_rate":sum(bool(correct(r)) for r in ok)/n,
        "decision_accuracy":sum(bool(r.get("decision_correct",False)) for r in ok)/n,
        "citation_contract_rate_completed":avg("citation_contract_ok"),
        "labeled_source_precision_completed":avg("source_precision"),
        "labeled_source_recall_completed":avg("source_recall"),
        "abstention_precision_completed":true_abstentions/len(abstained) if abstained else None,
        "abstention_recall_all_cases":true_abstentions/needs_abstention if needs_abstention else None,
        "conversation_pass_rate":sum(all(correct(r) for r in group)
                                     for group in scenarios.values())/len(scenarios),
        "followup_classification_accuracy":(
            sum(r.get("intent")=="follow_up" for r in ok if r.get("expected_intent")=="follow_up") /
            sum(r.get("expected_intent")=="follow_up" for r in rows)
            if any(r.get("expected_intent")=="follow_up" for r in rows) else None),
        "abstention_rate_completed":(sum(not r["answered"] for r in ok)/len(ok) if ok else None),
        "reported_input_tokens_completed":inputs, "reported_output_tokens_completed":outputs,
        "reported_llm_calls_completed":sum(r.get("llm_calls",0) for r in ok),
        "estimated_cost_completed":((inputs*prices[0]+outputs*prices[1])/1_000_000
                                    if prices is not None else None),
    }


def gate(report, min_samples, max_p95_ms=None, min_quality=None, max_error_rate=None):
    """Optional reproducible regression gates, not universal production SLOs."""
    checks = {}
    if max_p95_ms is not None:
        sample = report["success_latency_ms"]["elapsed_ms"]
        checks["p95_latency"] = sample["n"] >= min_samples and sample["p95"] <= max_p95_ms
    if min_quality is not None:
        checks["quality"] = report["quality_pass_rate"] >= min_quality
    if max_error_rate is not None:
        checks["noncompletion"] = report["noncompletion_rate"] <= max_error_rate
    return {"checks":checks, "passed":all(checks.values()) if checks else None}
