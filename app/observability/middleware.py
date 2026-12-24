"""Pure ASGI middleware: measure through streaming, not just headers."""
import asyncio
import json
import logging
from time import perf_counter
from uuid import uuid4

from app.observability.metrics import Metrics, RequestMeasurement, current, METHODS

log = logging.getLogger("eaka.telemetry")
EXCLUDED = {"/metrics", "/livez", "/readyz"}


def route_template(scope):
    # Only registered route templates, never scope["path"] or query strings.
    path = getattr(scope.get("route"), "path", None)
    return path if isinstance(path, str) else "unmatched"


class TelemetryMiddleware:
    def __init__(self, app, metrics: Metrics):
        self.app, self.metrics = app, metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") in EXCLUDED:
            return await self.app(scope, receive, send)
        start = perf_counter()
        m = RequestMeasurement(self.metrics, start)
        token = current.set(m)
        request_id = uuid4().hex
        status, finished, disconnected, crashed, cancelled = 0, None, False, False, False
        method = scope.get("method")
        method = method if method in METHODS else "OTHER"
        self.metrics.active.inc()

        async def receive_wrapped():
            nonlocal disconnected
            message = await receive()
            if message["type"] == "http.disconnect" and finished is None:
                disconnected = True
            return message

        async def send_wrapped(message):
            nonlocal status, finished
            if message["type"] == "http.response.start":
                status = message["status"]
                # A fresh opaque ID; do not trust arbitrary inbound X-Request-ID.
                headers = [(k,v) for k,v in message.get("headers",[]) if k.lower() != b"x-request-id"]
                message = {**message, "headers": [*headers,(b"x-request-id",request_id.encode())]}
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body",False):
                finished = perf_counter()

        try:
            await self.app(scope, receive_wrapped, send_wrapped)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except BaseException:
            crashed = True
            raise
        finally:
            route = route_template(scope)
            elapsed = (finished if finished is not None else perf_counter()) - start
            if finished is None:
                outcome = "disconnect" if disconnected or cancelled else "incomplete"
                if crashed and not disconnected:
                    outcome = "exception"
            elif m.is_stream:
                outcome = ("stream_error" if "error" in m.milestones else
                           "ok" if "final" in m.milestones else "incomplete")
            elif crashed:
                outcome = "exception"
            elif status >= 500:
                outcome = "server_error"
            elif status >= 400:
                outcome = "client_error"
            else:
                outcome = "ok"
            try:
                self.metrics.requests.labels(method,route,str(status or 0),outcome).inc()
                self.metrics.http_duration.labels(method,route,outcome).observe(elapsed)
                # Include pre-stream HTTP rejects of this known route as SSE attempts.
                if m.is_stream or (method=="POST" and route.endswith("/turns/stream")):
                    self.metrics.streams.labels(outcome).inc()
                    for event, value in m.milestones.items():
                        self.metrics.stream_milestone.labels(event,outcome).observe(value)
                log.info(json.dumps({"event":"http_request","request_id":request_id,
                    "method":method,"route":route,"status":status,"outcome":outcome,
                    "elapsed_ms":round(elapsed*1000,2),"stream_error_status":m.error_status,
                    "milestones_ms":{k:round(v*1000,2) for k,v in m.milestones.items()}},
                    separators=(",",":")))
            finally:
                self.metrics.active.dec()
                current.reset(token)
