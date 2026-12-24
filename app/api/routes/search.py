import logging

from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
)

from app.api.dependencies import (
    CurrentUser,
    DBSession,
)

from app.core.config import get_settings

from app.db.redis_client import redis_client

from app.rag.embeddings import (
    InvalidEmbeddingInput,
)

from app.services.retrieval_cache import (
    RetrievalCache,
)

from app.services.retrieval_service import (
    RetrievalService,
)

from app.schemas.search import (
    SearchRequest,
    SearchResponse,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1/search",

    tags=["Search"],
)


def get_retrieval_models(
    request: Request,
):

    return request.app.state.retrieval_models


def get_retrieval_cache():

    settings = get_settings()

    return RetrievalCache(
        redis_client=redis_client,

        enabled=(
            settings.retrieval_cache_enabled
        ),

        ttl_seconds=(
            settings.retrieval_cache_ttl_seconds
        ),
    )


@router.post(
    "",
    response_model=SearchResponse,
)
async def search(
    payload: SearchRequest,

    session: DBSession,

    current_user: CurrentUser,

    models: Annotated[
        object,

        Depends(get_retrieval_models),
    ],

    cache: Annotated[
        RetrievalCache,

        Depends(get_retrieval_cache),
    ],
):

    # Capture identity before the read-only service
    # releases its SQLAlchemy transaction.
    owner_id = current_user.id

    service = RetrievalService(
        session=session,

        models=models,

        cache=cache,

        settings=get_settings(),
    )

    try:

        return await service.search(
            owner_id=owner_id,

            request=payload,
        )

    except InvalidEmbeddingInput:

        raise HTTPException(
            status_code=422,

            detail=(
                "Query exceeds embedding model "
                "input constraints"
            ),
        )

    except RuntimeError as exc:

        logger.warning(
            "Retrieval execution failed: type=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=503,

            detail="Retrieval temporarily unavailable",
        )