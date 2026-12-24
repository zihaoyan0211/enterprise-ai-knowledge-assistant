from dataclasses import dataclass
from typing import Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict

from app.schemas.chat import TokenUsage


# Keep the provider schema simple; enforce semantic/cardinality constraints locally.
class EvidenceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str
    quote: str


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    evidence: list[EvidenceReference]


class AnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "insufficient_evidence"]
    claims: list[Claim]


class ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_id: int
    supported: bool


class VerificationDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answers_question: bool
    verdicts: list[ClaimVerdict]


T = TypeVar("T", bound=BaseModel)
Messages = list[dict[str, str]]


@dataclass(frozen=True)
class Completion(Generic[T]):
    value: T
    usage: TokenUsage


class LLMClient(Protocol):
    async def complete(self, messages: Messages, schema: type[T]) -> Completion[T]:
        ...


class ProviderUnavailable(RuntimeError):
    """Operational error; never presented as missing evidence."""
    pass


class InvalidModelOutput(RuntimeError):
    pass


class ModelRefusal(RuntimeError):
    pass
