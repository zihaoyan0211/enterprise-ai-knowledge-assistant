"""Uses Module09's actual test fixtures/seed + mounted Module10 middleware."""
from uuid import uuid4
from test_conversations_api import setup, create, login  # noqa: F401


def metric(m, name, labels):
    return m.registry.get_sample_value("eaka_"+name,labels) or 0


def test_real_turn_and_replay_usage(setup):
    client,headers,*_=setup
    m=client.app.state.eaka_metrics
    commits=metric(m,"turn_results_total",{"kind":"commit","status":"answered"})
    replays=metric(m,"turn_results_total",{"kind":"replay","status":"answered"})
    base_tokens=metric(m,"reported_llm_tokens_total",{"component":"agent","direction":"input"})
    streams=metric(m,"streams_total",{"outcome":"ok"})
    deltas=metric(m,"stream_event_seconds_count",{"event":"delta","outcome":"ok"})
    searches=metric(m,"retrieval_requests_total",{"cache":"miss"})
    phases={phase:metric(m,"phase_duration_seconds_count",{"phase":phase,"outcome":"ok"})
            for phase in ("snapshot","summary","context_pack","agent","search","publish")}
    cid=create(client,headers)
    path=f"/api/v1/conversations/{cid}/turns/stream"
    body={"question":"Vacation?","client_turn_id":str(uuid4()),"expected_revision":0}
    result=client.post(path,headers=headers,json=body)
    assert result.status_code==200 and "event: final" in result.text
    assert metric(m,"turn_results_total",{"kind":"commit","status":"answered"})==commits+1
    tokens=metric(m,"reported_llm_tokens_total",{"component":"agent","direction":"input"})
    assert tokens>base_tokens
    assert metric(m,"retrieval_requests_total",{"cache":"miss"})>searches
    for phase, before in phases.items():
        assert metric(m,"phase_duration_seconds_count",{"phase":phase,"outcome":"ok"})>before
    duplicate=client.post(path,headers=headers,json=body)
    assert duplicate.status_code==200 and "event: final" in duplicate.text
    assert metric(m,"turn_results_total",{"kind":"replay","status":"answered"})==replays+1
    assert metric(m,"reported_llm_tokens_total",{"component":"agent","direction":"input"})==tokens
    assert metric(m,"streams_total",{"outcome":"ok"})==streams+2
    assert metric(m,"stream_event_seconds_count",{"event":"delta","outcome":"ok"})==deltas+2


def test_actual_agent_failure_is_stream_error(setup):
    client,headers,*rest=setup
    m=client.app.state.eaka_metrics
    streams=metric(m,"streams_total",{"outcome":"stream_error"})
    deltas=metric(m,"stream_event_seconds_count",{"event":"delta","outcome":"stream_error"})
    commits=metric(m,"turn_results_total",{"kind":"commit","status":"answered"})
    errors=metric(m,"phase_duration_seconds_count",{"phase":"agent","outcome":"error"})
    rest[3].fail=True
    cid=create(client,headers)
    r=client.post(f"/api/v1/conversations/{cid}/turns/stream",headers=headers,
                  json={"question":"Vacation?","client_turn_id":str(uuid4())})
    assert r.status_code==200 and "event: error" in r.text and "event: final" not in r.text
    assert metric(m,"streams_total",{"outcome":"stream_error"})==streams+1
    assert metric(m,"stream_event_seconds_count",{"event":"delta","outcome":"stream_error"})==deltas
    assert metric(m,"turn_results_total",{"kind":"commit","status":"answered"})==commits
    assert metric(m,"phase_duration_seconds_count",{"phase":"agent","outcome":"error"})==errors+1


def test_pre_stream_auth_failure_counted(setup):
    client,headers,*_=setup
    m=client.app.state.eaka_metrics
    streams=metric(m,"streams_total",{"outcome":"client_error"})
    events=metric(m,"stream_event_seconds_count",{"event":"progress","outcome":"client_error"})
    cid=create(client,headers)
    other,_=login(client)
    r=client.post(f"/api/v1/conversations/{cid}/turns/stream",headers=other,
                  json={"question":"Vacation?","client_turn_id":str(uuid4())})
    assert r.status_code==404
    assert metric(m,"streams_total",{"outcome":"client_error"})==streams+1
    assert metric(m,"stream_event_seconds_count",{"event":"progress","outcome":"client_error"})==events
