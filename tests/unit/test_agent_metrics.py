from evaluation.agent_metrics import aggregate, score_agent_case


def test_agent_metrics_exclude_failures_from_quality_denominator_only_where_labeled():
    result = aggregate([{"decision_correct":True,"correctness_proxy":True,"rounds":2,
                         "tool_calls":3,"classification_correct":True,"llm_calls":8}], 2)
    assert result["decision_accuracy"] == 0.5
    assert result["classification_accuracy_completed"] == 1
    assert result["retried_cases"] == 1
    assert result["retry_correctness_proxy"] == 1
    assert result["request_failures"] == 1


def test_agent_metrics_use_total_usage_and_chat():
    case = {"id":"x","answerable":False,"expected_intent":"non_knowledge"}
    chat = {"status":"abstained","answer":"No answer","citations":[],
            "abstention_reason":"insufficient_evidence","llm_model":"fake","prompt_version":"v1",
            "usage":{"calls":0,"input_tokens":0,"output_tokens":0}}
    row = score_agent_case(case, {"chat":chat,"intent":"non_knowledge","stop_reason":"non_knowledge",
                                  "retrieval_rounds":0,"tool_calls":0,
                                  "total_usage":{"calls":1,"input_tokens":10,"output_tokens":5}},
                           "agent")
    assert row["llm_calls"] == 1
    assert row["classification_correct"]
    assert row["correctness_proxy"]
