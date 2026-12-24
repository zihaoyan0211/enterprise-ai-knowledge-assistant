import asyncio
import json
from uuid import uuid4
import httpx
import pytest

from evaluation.benchmark_conversation import measure_turn, verified_base

CASE={"id":"a","scenario":"s","question":"How many?","answerable":True,
      "expected_intent":"knowledge","expected_phrase_groups":[["15 days"]],"expected_sources":[]}

def event(name, payload):
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"

def execute(mode):
    cid=str(uuid4())
    async def handler(request):
        payload=json.loads(request.content)
        if mode=="http":
            return httpx.Response(401)
        prefix=event("progress",{"stage":"context"})
        if mode=="error":
            body=prefix+event("error",{"status":503})
        else:
            chat={"status":"answered","answer":"15 days [1]","citations":[
                {"number":1,"filename":"x","page_number":1,"quote":"15 days",
                 "start_offset":0,"end_offset":7}],"abstention_reason":None,
                "llm_model":"fake","prompt_version":"v1","usage":{"input_tokens":10,"output_tokens":2,"calls":1}}
            agent={"chat":chat,"total_usage":chat["usage"],"intent":"knowledge",
                   "retrieval_rounds":1,"tool_calls":1,"stop_reason":"answered","latency_ms":10}
            final={"conversation_id":cid,"client_turn_id":payload["client_turn_id"],"ordinal":1,
                   "assistant":{"content":chat["answer"]},"agent":agent,
                   "total_usage":{"input_tokens":12,"output_tokens":3,"calls":2},
                   "summary_status":"updated","history_context_tokens":5,"replayed":False}
            body=prefix+event("delta",{"text":chat["answer"]})
            if mode=="success":
                body+=event("final",final)
        return httpx.Response(200,content=body,headers={"Content-Type":"text/event-stream"})
    async def run():
        async with httpx.AsyncClient(base_url="http://test",transport=httpx.MockTransport(handler)) as c:
            return await measure_turn(c,cid,0,CASE,0,False,3)
    return asyncio.run(run())

def test_success_receipt_and_usage():
    row=execute("success")
    assert row["outcome"]=="ok"
    assert row["first_progress_ms"]<=row["first_delta_ms"]<=row["final_ms"]<=row["elapsed_ms"]
    assert row["input_tokens"]==12 and row["llm_calls"]==2

@pytest.mark.parametrize("mode,outcome",[("http","http_4xx"),("error","stream_error"),("partial","protocol_error")])
def test_failures(mode,outcome):
    row=execute(mode)
    assert row["outcome"]==outcome and row["elapsed_ms"] is not None
    assert row["final_ms"] is None

def test_base_url_security():
    assert verified_base("http://localhost:8000/")=="http://localhost:8000"
    with pytest.raises(ValueError):
        verified_base("http://example.com")
    with pytest.raises(ValueError):
        verified_base("https://user:pass@example.com")

def test_scenario_order_failure_skip_and_cleanup(monkeypatch):
    from evaluation import benchmark_conversation as bench
    ids=[]
    deletes=[]
    seen=[]
    async def handler(request):
        if request.method=="POST":
            cid=str(uuid4())
            ids.append(cid)
            return httpx.Response(201,json={"id":cid})
        deletes.append(request.url.path.rsplit("/",1)[-1])
        return httpx.Response(204)
    async def measured(client,cid,revision,case,repeat,cache,timeout):
        seen.append((cid,revision,case["id"]))
        return {**bench.row_for(case,repeat),"outcome":"ok" if case["id"]=="one" else "stream_error",
                "elapsed_ms":1}
    monkeypatch.setattr(bench,"measure_turn",measured)
    grouped={"s":[{**CASE,"id":key} for key in ("one","two","three")]}
    async def run():
        async with httpx.AsyncClient(base_url="http://test",transport=httpx.MockTransport(handler)) as c:
            return await bench.workload(c,grouped,1,1,False,3)
    rows,_,cleanup=asyncio.run(run())
    assert len(ids)==1 and deletes==ids and cleanup==0
    assert seen==[(ids[0],0,"one"),(ids[0],1,"two")]
    assert [r["outcome"] for r in rows]==["ok","stream_error","skipped_dependency"]
