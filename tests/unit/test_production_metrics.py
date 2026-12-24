from evaluation.production_metrics import nearest_rank, distribution, summarize, gate
import pytest

def test_nearest_rank():
    xs=list(range(1,101))
    assert [nearest_rank(xs,v) for v in (.5,.95,.99)]==[50,95,99]

def test_missing_and_small():
    assert distribution([None,None])["p99"] is None
    assert nearest_rank([3,1,2],.99)==3

@pytest.mark.parametrize("value",[float("nan"),float("inf"),-1])
def test_invalid_values(value):
    with pytest.raises(ValueError):
        nearest_rank([value],.95)

def rows():
    return [
        dict(outcome="ok",repeat=0,scenario="s",elapsed_ms=1000,first_progress_ms=10,
             first_delta_ms=800,final_ms=900,graph_ms=700,answered=True,
             correctness_proxy=True,citation_contract_ok=True,input_tokens=100,
             output_tokens=20,llm_calls=2,expected_intent="knowledge"),
        dict(outcome="stream_error",repeat=0,scenario="s",elapsed_ms=200,
             expected_intent="follow_up"),
        dict(outcome="skipped_dependency",repeat=0,scenario="s",elapsed_ms=None,
             expected_intent="follow_up"),
    ]

def test_error_denominators_and_cost():
    report=summarize(rows(),2,(1,2))
    assert report["attempt_error_rate"]==.5
    assert report["noncompletion_rate"]==pytest.approx(2/3)
    assert report["quality_pass_rate"]==pytest.approx(1/3)
    assert report["conversation_pass_rate"]==0
    assert report["success_latency_ms"]["elapsed_ms"]["p95"]==1000
    assert report["failed_attempt_latency_ms"]["p95"]==200
    assert report["estimated_cost_completed"]==pytest.approx(.00014)
    assert report["followup_classification_accuracy"]==0

def test_gate_sample_count():
    report=summarize(rows(),2)
    assert gate(report,20,max_p95_ms=5000)["passed"] is False
    assert gate(report,1,max_p95_ms=5000,min_quality=.3,max_error_rate=.7)["passed"] is True
    assert gate(report,1)["passed"] is None

def test_no_success():
    report=summarize([dict(outcome="setup_error",scenario="s",repeat=0)],1)
    assert report["attempt_error_rate"] is None
    assert report["success_latency_ms"]["elapsed_ms"]["n"]==0
    assert not gate(report,10,max_p95_ms=100)["passed"]

def test_comparison_dataset_guard_and_delta():
    from evaluation.compare_production import compare
    baseline=summarize(rows(),2)
    baseline["config"]={"dataset_sha256":"abc","variant":"off"}
    candidate=summarize(rows(),1)
    candidate["config"]={"dataset_sha256":"abc","variant":"on"}
    result=compare(baseline,candidate)
    assert result["metrics"]["completed_per_second"]["percent_change"]==100
    candidate["config"]["dataset_sha256"]="xyz"
    with pytest.raises(ValueError):
        compare(baseline,candidate)
