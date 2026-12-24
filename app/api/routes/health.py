import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.db.session import engine
from app.db.redis_client import redis_client


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/health",
    tags=["Health"],
)


@router.get("/live")
async def liveness():

    return {
        "status": "alive"
    }


@router.get("/ready")
async def readiness():

    checks = {
        "postgres": False,
        "redis": False,
    }

    try:
        async with engine.connect() as connection:

            await connection.execute(
                text("SELECT 1")
            )

        checks["postgres"] = True

    except Exception:
        logger.exception("PostgreSQL health check failed")

    try:
        checks["redis"] = bool(
            await redis_client.ping()
        )

    except Exception:
        logger.exception("Redis health check failed")

    ready = all(checks.values())

    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "unavailable",
            "dependencies": checks,
        },
    )