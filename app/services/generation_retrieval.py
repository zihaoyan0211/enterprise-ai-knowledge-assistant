from uuid import UUID

from app.db.session import AsyncSessionLocal
from app.rag.generation.context import ContextSource
from app.repositories.retrieval import RetrievalRepository
from app.schemas.search import SearchFilters, SearchRequest, SearchResponse
from app.services.retrieval_service import RetrievalService


class DatabaseRetrievalGateway:

    def __init__(self, models, cache, settings, session_factory=AsyncSessionLocal):
        self.models = models
        self.cache = cache
        self.settings = settings
        self.session_factory = session_factory

    async def search(self, owner_id: UUID, request: SearchRequest
                     ) -> SearchResponse:
        async with self.session_factory() as session:
            service = RetrievalService(session, self.models, self.cache, self.settings)
            return await service.search(owner_id, request)

    async def still_authorized(self, owner_id: UUID, filters: SearchFilters,
                               model_id: str,
                               sources: tuple[ContextSource, ...]) -> bool:
        async with self.session_factory() as session:
            repository = RetrievalRepository(session, owner_id, model_id, filters)
            fresh = await repository.hydrate([source.hit.chunk_id for source in sources])
            for source in sources:
                old = source.hit
                current = fresh.get(old.chunk_id)
                if current is None:
                    return False
                if (
                    current.document_id, current.chunk_index, current.content,
                    current.filename, current.page_number, current.section,
                ) != (
                    old.document_id, old.chunk_index, old.content,
                    old.filename, old.page_number, old.section,
                ):
                    return False
            return True
