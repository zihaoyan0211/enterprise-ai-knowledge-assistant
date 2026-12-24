from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.api.routes.health import router as health_router

from app.db.session import engine
from app.db.redis_client import redis_client

from app.api.routes.auth import router as auth_router

from app.core.security import validate_jwt_config

from app.api.routes.documents import (
    router as documents_router,
)

from app.api.routes.search import (
    router as search_router,
)

from app.rag.model_runtime import (
    RetrievalModels,
)

from app.api.routes.chat import router as chat_router

from app.api.routes.agent import router as agent_router
from app.services.agent_service import open_agent_runtime

from app.api.routes.conversations import (
    router as conversations_router,
)

from app.observability.install import (
    install_observability,
    make_readiness,
)

from app.db.session import AsyncSessionLocal


configure_logging()
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):

    validate_jwt_config()

    try:
        async with open_agent_runtime(
            get_settings()
        ) as runtime:

            app.state.agent_runtime = runtime

            yield

    finally:
        await redis_client.aclose()
        await engine.dispose()


def create_app() -> FastAPI:

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Enterprise RAG Knowledge Assistant",
        lifespan=lifespan,
    )

    application.state.retrieval_models = (
        RetrievalModels(settings)
    )

    application.include_router(health_router)
    application.include_router(auth_router)
    application.include_router(documents_router)
    application.include_router(search_router)
    application.include_router(chat_router)
    application.include_router(agent_router)
    application.include_router(conversations_router)

    install_observability(
        application,
        readiness=make_readiness(
            AsyncSessionLocal,
            str(settings.redis_url),
        ),
    )

    return application


app = create_app()
