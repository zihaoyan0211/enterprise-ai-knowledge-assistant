import uuid

from typing import Literal, Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    field_validator,
)


SearchMode = Literal[
    "semantic",
    "keyword",
    "hybrid",
    "hybrid_rerank"
]


QueryText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=1000,
    )
]


class SearchFilters(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    document_ids: list[uuid.UUID] | None = Field(
        default=None,
        max_length=100,
    )

    file_type: Literal[
        "pdf",
        "docx"
    ] | None = None

    page_number: int | None = Field(
        default=None,
        ge=1,
    )

    section: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
    )

    @field_validator("document_ids")
    @classmethod
    def normalize_document_ids(cls, value):

        if value is None:
            return None

        return sorted(
            set(value),
            key=str,
        )


class SearchRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    query: QueryText

    keyword_query: QueryText | None = None

    mode: SearchMode = "hybrid_rerank"

    vector_mode: Literal[
        "exact",
        "hnsw",
    ] = "exact"

    top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )

    filters: SearchFilters = Field(
        default_factory=SearchFilters,
    )

    use_cache: bool = True


class RankedRef(BaseModel):

    chunk_id: uuid.UUID

    semantic_score: FiniteFloat | None = None

    keyword_score: FiniteFloat | None = None

    rrf_score: FiniteFloat | None = None

    rerank_score: FiniteFloat | None = None


class SearchHit(RankedRef):

    document_id: uuid.UUID

    chunk_index: int

    filename: str

    content: str

    page_number: int | None

    section: str | None

    rank: int = 0


class SearchResponse(BaseModel):

    query: str

    mode: SearchMode

    model_id: str

    results: list[SearchHit]

    cache_hit: bool

    latency_ms: float