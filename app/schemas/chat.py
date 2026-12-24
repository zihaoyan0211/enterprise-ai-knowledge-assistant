from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.search import QueryText, SearchFilters


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: QueryText
    retrieval_query: QueryText | None = None
    filters: SearchFilters = Field(default_factory=SearchFilters)
    top_k: int = Field(default=5, ge=1, le=12)
    use_cache: bool = True  # Module 06 retrieval cache, not an answer cache.


class CitationInfo(BaseModel):
    number: int
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None
    section: str | None
    quote: str
    start_offset: int
    end_offset: int


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def plus(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            calls=self.calls + other.calls,
        )


AbstentionReason = Literal[
    "no_context", "insufficient_evidence", "invalid_citations",
    "verification_failed", "model_refusal", "sources_changed",
    "invalid_output", "budget_exceeded",
]


class ChatResponse(BaseModel):
    status: Literal["answered", "abstained"]
    answer: str
    citations: list[CitationInfo] = Field(default_factory=list)
    abstention_reason: AbstentionReason | None = None
    retrieval_model: str
    llm_model: str
    prompt_version: str
    retrieved_chunks: int
    context_chunks: int
    estimated_generation_input_tokens: int
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float
    verification_performed: bool
