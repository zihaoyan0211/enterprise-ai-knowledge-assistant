"""Attach to the existing FastAPI app once, before the server starts."""
import asyncio
import hmac
import os
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Header, HTTPException, Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from sqlalchemy import text
from redis.asyncio import Redis

from app.observability.metrics import Metrics
from app.observability.middleware import TelemetryMiddleware


def make_readiness(session_factory, redis_url: str):
    """One small DB query + Redis ping; no LLM/model/download in the probe."""
    async def pg():
        async with session_factory() as session:
            await session.execute(text("SELECT 1"))

    async def redis():
        async with Redis.from_url(redis_url, socket_connect_timeout=1.5,
                                   socket_timeout=1.5) as client:
            if not await client.ping():
                raise RuntimeError("Redis unavailable")

    async def check():
        async with asyncio.TaskGroup() as group:
            group.create_task(pg())
            group.create_task(redis())
    return check


def install_observability(app: FastAPI, readiness: Callable[[], Awaitable[None]] | None = None,
                          metrics_token: str | None = None) -> Metrics:
    if getattr(app.state,"eaka_metrics",None) is not None:
        raise RuntimeError("Observability already installed")
    # Read once when app is constructed. No public metrics if token is absent.
    token = metrics_token if metrics_token is not None else os.getenv("METRICS_TOKEN","")
    m = Metrics()
    app.state.eaka_metrics = m
    app.add_middleware(TelemetryMiddleware, metrics=m)

    @app.get("/metrics", include_in_schema=False)
    async def metrics(authorization: str | None = Header(default=None)):
        if not token:
            raise HTTPException(503, "Metrics disabled")
        supplied = (authorization or "").removeprefix("Bearer ")
        if not (authorization or "").startswith("Bearer ") or not hmac.compare_digest(
                supplied.encode(), token.encode()):
            raise HTTPException(401, "Unauthorized")
        return Response(generate_latest(m.registry), headers={
            "Content-Type":CONTENT_TYPE_LATEST,"Cache-Control":"no-store"})

    @app.get("/livez", include_in_schema=False)
    async def live():
        return {"status":"live"}

    @app.get("/readyz", include_in_schema=False)
    async def ready():
        if readiness is None:
            raise HTTPException(503, "Not ready")
        try:
            async with asyncio.timeout(3):
                await readiness()
        except Exception:
            raise HTTPException(503,"Not ready") from None
        return {"status":"ready"}

    return m
