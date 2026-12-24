"""Real PostgreSQL guard test using Module 03/06 fixtures; no LLM/network calls."""
import asyncio
import hashlib
from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import delete, update

from app.models import Chunk, Document
from app.rag.generation.context import ContextSource
from app.schemas.search import SearchFilters, SearchHit
from app.services.generation_retrieval import DatabaseRetrievalGateway
def register_and_login(client):
    email = f"module07-guard-{uuid4().hex}@example.com"
    password = "TestPassword-123!"
    response = client.post("/api/v1/auth/register",
                           json={"email": email, "password": password})
    assert response.status_code in (200, 201), response.text
    response = client.post("/api/v1/auth/login",
                           data={"username": email, "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_db_guard_checks_owner_status_and_content(client, test_session_factory):
    # Only run with the isolated Module 03 test database, never production.
    owner_headers = register_and_login(client)
    other_headers = register_and_login(client)
    owner = UUID(client.get("/api/v1/auth/me", headers=owner_headers).json()["id"])
    other = UUID(client.get("/api/v1/auth/me", headers=other_headers).json()["id"])

    async def scenario():
        doc_id, chunk_id = uuid4(), uuid4()
        text = "Full-time employees receive 15 days of annual vacation."
        model_id = "module07-test-profile"
        now = datetime.now(timezone.utc)
        async with test_session_factory() as session:
            session.add(Document(
                id=doc_id, owner_id=owner, filename="guard-test.pdf",
                storage_key=uuid4().hex, file_type="pdf", file_size=100,
                checksum=hashlib.sha256(str(doc_id).encode()).hexdigest(),
                status="ready", chunk_count=1, indexed_at=now, indexed_model=model_id,
            ))
            await session.flush()
            session.add(Chunk(
                id=chunk_id, document_id=doc_id, chunk_index=0,
                content=text, page_number=1, section=None, embedding_model=model_id,
                embedding=[1.0] + [0.0] * 383, metadata_={},
            ))
            await session.commit()
        gateway = DatabaseRetrievalGateway(None, None, None,
                                            session_factory=test_session_factory)
        source = ContextSource("S1", SearchHit(
            chunk_id=chunk_id, document_id=doc_id, chunk_index=0,
            content=text, filename="guard-test.pdf", page_number=1,
            section=None, rank=1,
        ))
        filters = SearchFilters()
        try:
            assert await gateway.still_authorized(owner, filters, model_id, (source,))
            assert not await gateway.still_authorized(other, filters, model_id, (source,))
            assert not await gateway.still_authorized(
                owner, SearchFilters(document_ids=[]), model_id, (source,))
            async with test_session_factory() as session:
                await session.execute(update(Chunk).where(Chunk.id == chunk_id)
                                      .values(content="Changed text."))
                await session.commit()
            assert not await gateway.still_authorized(owner, filters, model_id, (source,))
            async with test_session_factory() as session:
                await session.execute(update(Chunk).where(Chunk.id == chunk_id)
                                      .values(content=text))
                await session.execute(update(Document).where(Document.id == doc_id)
                                      .values(status="deleting"))
                await session.commit()
            assert not await gateway.still_authorized(owner, filters, model_id, (source,))
        finally:
            async with test_session_factory() as session:
                await session.execute(delete(Document).where(Document.id == doc_id))
                await session.commit()

    asyncio.run(scenario())
