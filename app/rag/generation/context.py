from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from pydantic import BaseModel

from app.rag.generation.contracts import AnswerDraft, Messages
from app.rag.generation.prompts import compact_json, generation_messages
from app.schemas.search import SearchHit


class TokenBudgetExceeded(ValueError):
    pass


class TokenCounter:
    def __init__(self, model: str):
        import tiktoken

        try:
            self.encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            # Estimate for a model not yet mapped by the installed tokenizer.
            self.encoding = tiktoken.get_encoding("o200k_base")

    def __call__(self, text: str) -> int:
        # Treat special-looking strings in arbitrary documents as normal text.
        return len(self.encoding.encode(text, disallowed_special=()))


@lru_cache(maxsize=8)
def get_token_counter(model: str) -> TokenCounter:
    return TokenCounter(model)


@dataclass(frozen=True)
class TokenBudget:
    count: Callable[[str], int]
    total_tokens: int
    output_tokens: int
    margin_tokens: int

    @property
    def input_limit(self) -> int:
        return self.total_tokens - self.output_tokens - self.margin_tokens

    def estimate(self, messages: Messages, schema: type[BaseModel]) -> int:
        # Includes the full serialized prompt and schema, not just chunk text.
        # This is an estimate, not an exact provider accounting formula.
        return self.count(compact_json(messages)) + self.count(
            compact_json(schema.model_json_schema())
        )

    def fits(self, messages: Messages, schema: type[BaseModel]) -> bool:
        if self.input_limit <= 0:
            raise TokenBudgetExceeded("Invalid context budget")
        return self.estimate(messages, schema) <= self.input_limit


@dataclass(frozen=True)
class ContextSource:
    source_id: str
    hit: SearchHit

    def prompt_data(self) -> dict:
        # Backend IDs and filenames are intentionally absent from LLM input.
        return {"source_id": self.source_id, "content": self.hit.content}


@dataclass(frozen=True)
class PackedContext:
    sources: tuple[ContextSource, ...]
    messages: Messages
    estimated_tokens: int

    def prompt_sources(self) -> list[dict]:
        return [source.prompt_data() for source in self.sources]


def pack_context(question: str, hits: list[SearchHit],
                 budget: TokenBudget) -> PackedContext:
    messages = generation_messages(question, [])
    if not budget.fits(messages, AnswerDraft):
        raise TokenBudgetExceeded("Question and instructions exceed budget")

    selected: list[ContextSource] = []
    seen_ids = set()
    for hit in hits:  # Module 06's final ranking, strongest first.
        if hit.chunk_id in seen_ids or not hit.content.strip():
            continue
        seen_ids.add(hit.chunk_id)
        candidate = ContextSource(f"S{len(selected) + 1}", hit)
        trial = generation_messages(
            question, [s.prompt_data() for s in [*selected, candidate]]
        )
        if budget.fits(trial, AnswerDraft):
            selected.append(candidate)
            messages = trial
        # Skip an oversized chunk; do not silently truncate evidence.
    return PackedContext(tuple(selected), messages,
                         budget.estimate(messages, AnswerDraft))
