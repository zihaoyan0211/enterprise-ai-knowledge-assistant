from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from app.api.dependencies import CurrentUser, DBSession
from app.api.routes.chat import get_generation_service
from app.rag.agent.contracts import IncompleteAgentThread
from app.rag.embeddings import InvalidEmbeddingInput
from app.schemas.agent import AgentRequest, AgentResponse
from app.services.agent_service import AgentRuntime
from app.services.generation_service import GenerationService

router = APIRouter(
    prefix="/api/v1/agent",
    tags=["Agent"],
)


def get_agent_runtime(request: Request) -> AgentRuntime:
    return request.app.state.agent_runtime


RuntimeDependency = Annotated[AgentRuntime, Depends(get_agent_runtime)]
GenerationDependency = Annotated[GenerationService, Depends(get_generation_service)]


@router.post("/chat", response_model=AgentResponse)
async def agent_chat(payload: AgentRequest, session: DBSession,
                     current_user: CurrentUser, runtime: RuntimeDependency,
                     generation: GenerationDependency) -> AgentResponse:
    owner_id = current_user.id
    await session.rollback()
    try:
        return await runtime.answer(owner_id, payload, generation)
    except IncompleteAgentThread:
        raise HTTPException(409, "Agent thread incomplete; reset or start a new thread") from None
    except InvalidEmbeddingInput:
        raise HTTPException(422, "Retrieval query is too long for embedding") from None
    except (TimeoutError, RuntimeError):
        raise HTTPException(503, "AI service temporarily unavailable") from None


@router.delete("/threads/{thread_id}", status_code=204)
async def reset_thread(thread_id: UUID, session: DBSession,
                       current_user: CurrentUser, runtime: RuntimeDependency):
    owner_id = current_user.id
    await session.rollback()
    try:
        await runtime.reset(owner_id, thread_id)
    except TimeoutError:
        raise HTTPException(503, "Agent reset temporarily unavailable") from None
    return Response(status_code=204)
