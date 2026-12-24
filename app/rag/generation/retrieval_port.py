from typing import Protocol
from uuid import UUID

from app.rag.generation.context import ContextSource
from app.schemas.search import SearchRequest, SearchResponse, SearchFilters


class RetrievalGateway(Protocol):
    async def search(self, owner_id: UUID, request: SearchRequest
                     ) -> SearchResponse:
        ...

    async def still_authorized(self, owner_id: UUID, filters: SearchFilters,
                               model_id: str,
                               sources: tuple[ContextSource, ...]) -> bool:
        ...
