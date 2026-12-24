from uuid import UUID

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, StringConstraints
from typing import Annotated

from app.observability.metrics import phase, record_search
from app.rag.generation.retrieval_port import RetrievalGateway
from app.schemas.chat import ChatRequest
from app.schemas.search import SearchRequest, SearchResponse


class SearchToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                           max_length=300)]


def make_search_tool(gateway: RetrievalGateway, owner_id: UUID,
                     request: ChatRequest) -> StructuredTool:
    # The model can choose query strings only. Identity, filters and bounds
    # are bound by trusted server code and never exposed as tool arguments.
    async def search(query: str) -> SearchResponse:
        with phase("search"):
            result = await gateway.search(owner_id, SearchRequest(
                query=query, filters=request.filters, mode="hybrid_rerank",
                vector_mode="exact", top_k=max(8, request.top_k),
                use_cache=request.use_cache,
            ))
        cache_outcome = result.cache_hit
        # Cache-disabled traffic is excluded from hit-rate denominator.
        if request.use_cache:
            record_search(cache_outcome)
        return result

    return StructuredTool.from_function(
        coroutine=search, name="search_knowledge",
        description="Search authorized enterprise document chunks.",
        args_schema=SearchToolArgs,
    )
