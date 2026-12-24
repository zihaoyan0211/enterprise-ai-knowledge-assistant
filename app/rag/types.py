from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParsedBlock:

    content: str

    page_number: int | None = None

    section: str | None = None

    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkDraft:

    chunk_index: int

    content: str

    token_count: int

    page_number: int | None

    section: str | None

    metadata: dict = field(default_factory=dict)


class ProcessingError(Exception):
    """Non-retryable document processing error."""