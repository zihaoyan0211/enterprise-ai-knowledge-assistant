import asyncio
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from app.observability.install import install_observability
from app.observability.metrics import phase, stream_event, current
from app.observability.middleware import TelemetryMiddleware
from app.observability.metrics import Metrics


def make_app():
    app=FastAPI()
    async def ready():
        return None
    m=install_observability(app,ready,metrics_token="dev-secret")
    @app.get("/items/{item_id}")
    async def item(item_id: str):
        return {"id":item_id}
    @app.post("/api/v1/conversations/{cid}/turns/stream")
    async def stream(cid: str, fail: bool=False):
        async def events():
            with phase("agent"):
                stream_event("progress")
                yield 'event: progress\ndata: {}\n\n'
                if fail:
                    stream_event("error",503)
                    yield 'event: error\ndata: {"status":503}\n\n'
                    return
                stream_event("delta")
                yield 'event: delta\ndata: {"text":"a"}\n\n'
                stream_event("delta")  # same milestone must not double count
                yield 'event: delta\ndata: {"text":"b"}\n\n'
                stream_event("final")
                yield 'event: final\ndata: {}\n\n'
        return StreamingResponse(events(),media_type="text/event-stream")
    return app,m


def get(m,name,labels):
    return m.registry.get_sample_value("eaka_"+name,labels)


def test_metrics_protected_and_probe_excluded():
    app,m=make_app()
    with TestClient(app) as c:
        assert c.get("/metrics").status_code==401
        assert c.get("/metrics",headers={"Authorization":"Bearer wrong"}).status_code==401
        assert c.get("/livez").json()=={"status":"live"}
        assert c.get("/readyz").status_code==200
        response=c.get("/metrics",headers={"Authorization":"Bearer dev-secret"})
        assert response.status_code==200 and "eaka_http_inflight" in response.text
        assert not any("route=\"/metrics\"" in l for l in response.text.splitlines())


def test_route_template_and_privacy():
    app,m=make_app()
    with TestClient(app) as c:
        r=c.get("/items/private-id?secret=private-secret")
        assert len(r.headers["x-request-id"])==32
        c.get("/items/another-id")
        c.get("/unknown/private-secret")
        data=c.get("/metrics",headers={"Authorization":"Bearer dev-secret"}).text
    assert get(m,"http_requests_total",dict(method="GET",route="/items/{item_id}",status="200",outcome="ok"))==2
    assert "private-id" not in data and "private-secret" not in data
    assert get(m,"http_requests_total",dict(method="GET",route="unmatched",status="404",outcome="client_error"))==1


def test_stream_milestones_success_and_error():
    app,m=make_app()
    with TestClient(app) as c:
        path="/api/v1/conversations/test/turns/stream"
        assert c.post(path).status_code==200
        assert c.post(path,params={"fail":"true"}).status_code==200
    assert get(m,"streams_total",{"outcome":"ok"})==1
    assert get(m,"streams_total",{"outcome":"stream_error"})==1
    assert get(m,"stream_event_seconds_count",{"event":"delta","outcome":"ok"})==1
    assert get(m,"stream_event_seconds_count",{"event":"delta","outcome":"stream_error"}) is None
    assert get(m,"stream_event_seconds_count",{"event":"final","outcome":"ok"})==1
    assert get(m,"http_inflight",{})==0
    assert get(m,"phase_duration_seconds_count",{"phase":"agent","outcome":"ok"})==2


def test_readiness_failure_sanitized():
    app=FastAPI()
    async def broken():
        raise RuntimeError("secret uri")
    install_observability(app,broken,metrics_token="")
    with TestClient(app) as c:
        r=c.get("/readyz")
        assert r.status_code==503 and "secret" not in r.text
        assert c.get("/metrics").status_code==503


def test_disconnect_partial_milestones():
    m=Metrics()
    async def app(scope,receive,send):
        await send({"type":"http.response.start","status":200,"headers":[]})
        stream_event("progress")
        await send({"type":"http.response.body","body":b"progress","more_body":True})
        await receive()
        # Server returns due to disconnect before response completion.
    async def receive():
        return {"type":"http.disconnect"}
    async def send(message):
        pass
    async def run():
        await TelemetryMiddleware(app,m)({"type":"http","method":"POST","path":"/stream"},receive,send)
        assert current.get() is None
    asyncio.run(run())
    assert get(m,"streams_total",{"outcome":"disconnect"})==1
    assert get(m,"stream_event_seconds_count",{"event":"progress","outcome":"disconnect"})==1
    assert get(m,"http_inflight",{})==0
