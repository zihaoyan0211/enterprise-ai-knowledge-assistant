from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.schemas.chat import ChatRequest, ChatResponse, TokenUsage

Intent = Literal["knowledge", "follow_up", "non_knowledge", "unknown"]


class AgentRequest(ChatRequest):
    # This is an agent thread, not a Conversation database ID.
    thread_id: UUID | None = None
    retrieval_query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                                       max_length=300)] | None = None

    def chat_request(self) -> ChatRequest:
        return ChatRequest.model_validate(self.model_dump(exclude={"thread_id"}))


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    thread_id: UUID
    run_id: UUID
    resolved_question: str
    intent: Intent
    stop_reason: str
    retrieval_rounds: int
    tool_calls: int
    trace: list[str] = Field(default_factory=list)
    chat: ChatResponse
    total_usage: TokenUsage
    latency_ms: float
