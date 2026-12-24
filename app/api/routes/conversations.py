import asyncio
from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import StreamingResponse

from app.observability.metrics import record_turn, stream_event
from app.api.dependencies import CurrentUser, DBSession
from app.api.routes.agent import get_agent_runtime
from app.api.routes.chat import get_generation_service, sse
from app.core.config import get_settings
from app.db.session import AsyncSessionLocal
from app.rag.embeddings import InvalidEmbeddingInput
from app.repositories.conversation import ConversationConflict, ConversationNotFound
from app.schemas.conversation import (
    ConversationCreate, ConversationRead, ConversationRename, HistoryPage, TurnRead, TurnRequest,
)
from app.services.agent_service import AgentRuntime
from app.services.conversation_agent import ConversationAgent
from app.services.conversation_context import ConversationOptions
from app.services.conversation_service import ConversationService
from app.services.generation_service import GenerationService

router = APIRouter(prefix="/api/v1/conversations", tags=["conversations"])


def get_conversation_service():
    s = get_settings()
    return ConversationService(AsyncSessionLocal, ConversationOptions(
        s.conversation_history_tokens, s.conversation_recent_turns,
        s.conversation_summary_tokens, s.conversation_summary_batch,
        s.conversation_enable_summary))


Service = Annotated[ConversationService, Depends(get_conversation_service)]
Runtime = Annotated[AgentRuntime, Depends(get_agent_runtime)]
Generation = Annotated[GenerationService, Depends(get_generation_service)]


def error_fields(exc):
    if isinstance(exc, ConversationNotFound):
        return 404, "not_found", "Conversation not found"
    if isinstance(exc, ConversationConflict):
        return 409, "conversation_conflict", "Conversation changed or turn ID reused; refresh before retry"
    if isinstance(exc, InvalidEmbeddingInput):
        return 422, "invalid_query", "Retrieval query is too long"
    if isinstance(exc, (TimeoutError, RuntimeError)):
        return 503, "ai_unavailable", "AI service temporarily unavailable"
    return 500, "internal_error", "Request could not be completed"


async def owner_from(user, session):
    owner_id = user.id
    await session.rollback()
    return owner_id


async def checked(awaitable):
    try:
        return await awaitable
    except Exception as exc:
        status, _, detail = error_fields(exc)
        raise HTTPException(status, detail) from None


@router.post("", response_model=ConversationRead, status_code=201)
async def create_conversation(payload: ConversationCreate, session: DBSession,
                              current_user: CurrentUser, service: Service):
    return await checked(service.create(await owner_from(current_user, session), payload))


@router.get("", response_model=list[ConversationRead])
async def list_conversations(session: DBSession, current_user: CurrentUser, service: Service,
                             limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
    return await checked(service.list(await owner_from(current_user, session), limit, offset))


@router.get("/{cid}", response_model=ConversationRead)
async def get_conversation(cid: UUID, session: DBSession, current_user: CurrentUser, service: Service):
    return await checked(service.get(await owner_from(current_user, session), cid))


@router.patch("/{cid}", response_model=ConversationRead)
async def rename_conversation(cid: UUID, payload: ConversationRename, session: DBSession,
                              current_user: CurrentUser, service: Service):
    return await checked(service.rename(await owner_from(current_user, session), cid, payload))


@router.delete("/{cid}", status_code=204)
async def delete_conversation(cid: UUID, session: DBSession, current_user: CurrentUser, service: Service):
    await checked(service.delete(await owner_from(current_user, session), cid))
    return Response(status_code=204)


@router.get("/{cid}/messages", response_model=HistoryPage)
async def get_messages(cid: UUID, response: Response, session: DBSession, current_user: CurrentUser, service: Service,
                       before: int | None = Query(None, ge=1), limit: int = Query(20, ge=1, le=50)):
    response.headers["Cache-Control"] = "no-store"
    return await checked(service.history(await owner_from(current_user, session), cid, before, limit))


@router.post("/{cid}/turns", response_model=TurnRead)
async def create_turn(cid: UUID, payload: TurnRequest, response: Response, session: DBSession, current_user: CurrentUser,
                      service: Service, runtime: Runtime, generation: Generation):
    response.headers["Cache-Control"] = "no-store"
    owner = await owner_from(current_user, session)
    result = await checked(service.send(owner, cid, payload, generation,
                                       ConversationAgent(runtime.options)))
    record_turn(result)
    return result


@router.post("/{cid}/turns/stream", response_class=StreamingResponse,
             responses={200: {"content": {"text/event-stream": {}}}})
async def stream_turn(cid: UUID, payload: TurnRequest, session: DBSession, current_user: CurrentUser,
                      service: Service, runtime: Runtime, generation: Generation):
    owner = await owner_from(current_user, session)
    # Ownership check before headers; check again in snapshot and transaction.
    await checked(service.get(owner, cid))

    async def events() -> AsyncIterator[str]:
        queue: asyncio.Queue = asyncio.Queue()

        def progress(event):
            queue.put_nowait(("progress", event))

        async def work():
            try:
                result = await service.send(owner, cid, payload, generation,
                    ConversationAgent(runtime.options), progress)
                record_turn(result)
                queue.put_nowait(("committed", result))
            except Exception as exc:
                status, code, detail = error_fields(exc)
                queue.put_nowait(("error", {"status": status, "code": code, "detail": detail}))

        task = asyncio.create_task(work())
        try:
            yield sse("meta", {"client_turn_id": str(payload.client_turn_id)})
            while True:
                try:
                    event, value = await asyncio.wait_for(queue.get(), timeout=10)
                except TimeoutError:
                    if task.done() and queue.empty():
                        stream_event("error", 503)
                        yield sse("error", {"status": 503, "code": "interrupted",
                                            "detail": "Agent execution interrupted"})
                        break
                    yield ": heartbeat\n\n"
                    continue
                if event == "error":
                    stream_event("error", value["status"])
                    yield sse("error", value)
                    break
                if event == "progress":
                    stream_event("progress")
                    yield sse(event, value)
                    continue
                # Successfully committed. Only now release answer fragments.
                answer = value.assistant.content
                for offset in range(0, len(answer), 40):
                    stream_event("delta")
                    yield sse("delta", {"text": answer[offset:offset+40]})
                stream_event("final")
                yield sse("final", value.model_dump(mode="json"))
                break
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    return StreamingResponse(events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
