"""Optional loopback-only smoke: true TCP, Uvicorn, deliberately delayed SSE."""
import asyncio
import json
import socket
import threading
import time
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from app.observability.install import install_observability
from app.observability.metrics import stream_event
from evaluation.benchmark_conversation import measure_turn


def frame(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def test_live_sse_first_delta_after_progress():
    app=FastAPI()
    install_observability(app,metrics_token="test")
    cid=str(uuid4())

    @app.post("/api/v1/conversations/{conversation_id}/turns/stream")
    async def stream(conversation_id: str, payload:dict):
        async def events():
            stream_event("progress")
            yield frame("progress",{"stage":"context"})
            await asyncio.sleep(.12)
            text="15 days [1]"
            stream_event("delta")
            yield frame("delta",{"text":text})
            chat={"status":"answered","answer":text,"citations":[
                {"number":1,"filename":"x","page_number":1,"quote":"15 days",
                 "start_offset":0,"end_offset":7}],"abstention_reason":None,
                "llm_model":"fake","prompt_version":"v1","usage":{"input_tokens":10,"output_tokens":2,"calls":1}}
            agent={"chat":chat,"total_usage":chat["usage"],"intent":"knowledge",
                   "retrieval_rounds":1,"tool_calls":1,"stop_reason":"answered","latency_ms":120}
            stream_event("final")
            yield frame("final",{"conversation_id":conversation_id,"client_turn_id":payload["client_turn_id"],
                "ordinal":1,"assistant":{"content":text},"agent":agent,"total_usage":chat["usage"],
                "summary_status":"unchanged","history_context_tokens":0,"replayed":False})
        return StreamingResponse(events(),media_type="text/event-stream")

    sock=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    sock.bind(("127.0.0.1",0))
    port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(app,log_level="critical",access_log=False))
    thread=threading.Thread(target=lambda:server.run(sockets=[sock]),daemon=True)
    thread.start()
    try:
        deadline=time.monotonic()+5
        while not server.started and time.monotonic()<deadline:
            time.sleep(.01)
        assert server.started
        case={"id":"smoke","scenario":"s","question":"Vacation?","answerable":True,
              "expected_phrase_groups":[["15 days"]],"expected_intent":"knowledge"}
        async def run():
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",trust_env=False) as c:
                return await measure_turn(c,cid,0,case,0,False,5)
        row=asyncio.run(run())
        assert row["outcome"]=="ok"
        # Buffering the entire response would collapse these two arrival times.
        assert row["first_delta_ms"]-row["first_progress_ms"]>=60
        assert row["elapsed_ms"]>=row["final_ms"]
    finally:
        server.should_exit=True
        thread.join(timeout=5)
        sock.close()
