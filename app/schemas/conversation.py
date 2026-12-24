from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.schemas.agent import AgentResponse
from app.schemas.chat import ChatRequest, TokenUsage

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class ConversationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Title = "New conversation"


class ConversationRename(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Title


class ConversationRead(BaseModel):
    id: UUID
    title: str
    revision: int
    created_at: datetime
    updated_at: datetime


class TurnRequest(ChatRequest):
    # Stable per logical user action; never supplied by the LLM.
    client_turn_id: UUID
    expected_revision: int | None = Field(default=None, ge=0)
    retrieval_query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                                      max_length=300)] | None = None

    def chat_request(self) -> ChatRequest:
        return ChatRequest.model_validate(self.model_dump(
            exclude={"client_turn_id", "expected_revision"}))


class MessageRead(BaseModel):
    id: UUID
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class TurnRead(BaseModel):
    conversation_id: UUID
    client_turn_id: UUID
    ordinal: int
    user: MessageRead
    assistant: MessageRead
    agent: AgentResponse
    total_usage: TokenUsage
    summary_usage: TokenUsage
    summary_status: str
    summary_through_turn: int
    history_context_tokens: int
    redacted: bool = False
    replayed: bool = False


class HistoryPage(BaseModel):
    revision: int
    items: list[TurnRead]
    next_before: int | None = None
