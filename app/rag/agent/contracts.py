from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict


class ClassificationDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Literal["knowledge", "follow_up", "non_knowledge"]


class RetrievalPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    standalone_question: str
    tool: Literal["search_knowledge"]
    queries: list[str]


class EvidenceGrade(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sufficient: bool
    supporting_ids: list[str]
    missing_aspects: list[str]


@dataclass(frozen=True)
class AgentOptions:
    max_rounds: int = 2
    max_queries_per_round: int = 3
    # Whole logical request including checkpoint and lock waiting, best effort.
    timeout_seconds: float = 180.0

    def __post_init__(self):
        if not (1 <= self.max_rounds <= 3 and 1 <= self.max_queries_per_round <= 3):
            raise ValueError("Agent bounds must be between 1 and 3")
        if not 1 <= self.timeout_seconds <= 600:
            raise ValueError("Invalid agent timeout")

    @property
    def recursion_limit(self) -> int:
        # classify + (plan/retrieve/grade/generate)*rounds + finish/abstain + slack
        return 4 * self.max_rounds + 8


class IncompleteAgentThread(RuntimeError):
    pass


class EvidenceChanged(ValueError):
    pass
