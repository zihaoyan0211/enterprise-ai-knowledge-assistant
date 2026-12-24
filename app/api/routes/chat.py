from dotenv import load_dotenv
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from google import genai
from google.genai import types

from app.api.dependencies import CurrentUser, DBSession
from app.api.routes.search import get_retrieval_cache, get_retrieval_models
from app.core.config import get_settings
from app.rag.embeddings import InvalidEmbeddingInput
from app.rag.generation.context import TokenBudget, get_token_counter
from app.rag.generation.contracts import ProviderUnavailable
from app.rag.generation.google_genai_client import GoogleGenAILLMClient
from app.rag.generation.prompts import compact_json
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.generation_retrieval import DatabaseRetrievalGateway
from app.services.generation_service import GenerationService
from app.services.retrieval_cache import RetrievalCache

load_dotenv(override=True)

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


async def get_generation_service(
    models: Annotated[object, Depends(get_retrieval_models)],
    cache: Annotated[RetrievalCache, Depends(get_retrieval_cache)],
) -> AsyncIterator[GenerationService]:
    settings = get_settings()
    if not settings.google_api_key or not settings.llm_model:
        raise HTTPException(503, "LLM is not configured")
    counter = await run_in_threadpool(get_token_counter, settings.llm_model)
    # Request-scoped provider connection for clarity; reuse in lifespan later.
    async with genai.Client(
        vertexai=False,
        api_key=settings.google_api_key,
        http_options=types.HttpOptions(
            timeout=int(settings.llm_timeout_seconds * 1000),
            retry_options=types.HttpRetryOptions(attempts=2),
        ),
    ).aio as client:
        yield GenerationService(
            DatabaseRetrievalGateway(models, cache, settings),
            GoogleGenAILLMClient(client, settings.llm_model,
                                 settings.rag_max_output_tokens),
            TokenBudget(counter,
                        settings.rag_total_tokens,
                        settings.rag_max_output_tokens,
                        settings.rag_margin_tokens),
            settings.llm_model,
            settings.rag_verify_claims,
        )


Service = Annotated[GenerationService, Depends(get_generation_service)]


async def run_chat(payload: ChatRequest, session: DBSession,
                   current_user: CurrentUser, service: Service) -> ChatResponse:
    # Capture the authenticated owner before rollback expires the ORM User.
    owner_id = current_user.id
    await session.rollback()  # read-only authentication transaction
    try:
        return await service.answer(owner_id, payload)
    except InvalidEmbeddingInput:
        raise HTTPException(422, "Retrieval query is too long for embedding") from None
    except (ProviderUnavailable, RuntimeError):
        # Model/runtime errors: no raw internal details in HTTP responses.
        raise HTTPException(503, "AI service temporarily unavailable") from None


@router.post("", response_model=ChatResponse)
async def chat(payload: ChatRequest, session: DBSession,
               current_user: CurrentUser, service: Service) -> ChatResponse:
    return await run_chat(payload, session, current_user, service)


def sse(event: str, value: object) -> str:
    return f"event: {event}\ndata: {compact_json(value)}\n\n"


@router.post("/stream", response_class=StreamingResponse,
             responses={200: {"content": {"text/event-stream": {}}}})
async def chat_stream(payload: ChatRequest, session: DBSession,
                      current_user: CurrentUser, service: Service):
    # Deliberate validated/buffered SSE: never emit unchecked model output.
    # Complete provider calls & auth checks before headers; no DB inside stream.
    result = await run_chat(payload, session, current_user, service)

    async def events() -> AsyncIterator[str]:
        yield sse("meta", {"status": result.status, "delivery": "buffered"})
        # Unicode-safe slices; not upstream model-token streaming.
        for offset in range(0, len(result.answer), 40):
            yield sse("delta", {"text": result.answer[offset:offset + 40]})
        yield sse("final", result.model_dump(mode="json"))

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
