from dataclasses import dataclass, field
from typing import TypedDict
from uuid import UUID

from app.rag.agent.contracts import AgentOptions
from app.schemas.agent import Intent
from app.schemas.chat import AbstentionReason, ChatRequest, ChatResponse, TokenUsage
from app.schemas.search import SearchResponse
from app.services.generation_service import GenerationService


class AgentState(TypedDict):
    # Checkpointed: small control state and one previous answered question.
    intent: Intent
    rounds: int
    tool_calls: int
    route: str
    trace: list[str]
    last_question: str
    completed: bool


def initial_state(last_question: str = "") -> AgentState:
    return {
        "intent": "unknown", "rounds": 0, "tool_calls": 0,
        "route": "", "trace": [], "last_question": last_question,
        "completed": False,
    }


@dataclass
class RunContext:
    # Per invocation. Runtime.context is not part of checkpointed state.
    owner_id: UUID
    request: ChatRequest
    generation: GenerationService
    options: AgentOptions
    resolved_question: str
    seen_queries: set[str] = field(default_factory=set)
    pending_queries: list[str] = field(default_factory=list)
    missing_aspects: list[str] = field(default_factory=list)
    responses: list[SearchResponse] = field(default_factory=list)
    selected: SearchResponse | None = None
    result: ChatResponse | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    reason: AbstentionReason = "insufficient_evidence"
    stop_reason: str = "retrieval_exhausted"
    history_context: str = ""
