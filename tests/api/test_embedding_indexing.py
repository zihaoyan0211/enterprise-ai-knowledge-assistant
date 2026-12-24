import asyncio
import uuid

from datetime import timedelta

from unittest.mock import AsyncMock

import numpy as np
import pymupdf
import pytest

from sqlalchemy import select, delete, update
from sqlalchemy.engine import make_url

from app.core.config import get_settings
from app.core.embedding_config import (
    embedding_model_id,
)

from app.models.document import Document
from app.models.chunk import Chunk
from app.models.prepared_chunk import PreparedChunk

from app.repositories.chunk import ChunkRepository

from app.services.document_service import build_storage
from app.services.embedding_cache import EmbeddingCache

from app.workers.ingestion import (
    run_once as ingest_once,
)

from app.workers.embedding import (
    run_once as index_once,
    claim_next,
    load_prepared,
    publish_index,
    fail_claim,
    utcnow,
)


PASSWORD = "TestPassword123!"


class FakeEmbeddingEngine:

    dimension = 384

    device = "cpu"

    def __init__(self, settings):

        self.model_id = embedding_model_id(
            settings
        )

    def encode_passages(self, texts):

        result = np.zeros(
            (len(texts), 384),
            dtype=np.float32,
        )

        result[:, 0] = 1.0

        return result


@pytest.fixture
def indexing_settings(
    tmp_path,
    monkeypatch,
):

    settings = get_settings()

    monkeypatch.setattr(
        settings,
        "upload_dir",
        str(tmp_path),
    )

    monkeypatch.setattr(
        settings,
        "embedding_revision",
        "a" * 40,
    )

    return settings


@pytest.fixture
def fake_embedding_engine(
    indexing_settings,
):

    return FakeEmbeddingEngine(
        indexing_settings
    )


@pytest.fixture
def no_cache():

    return EmbeddingCache(
        redis_client=AsyncMock(),
        enabled=False,
    )


@pytest.fixture
def clean_indexing_database(
    test_database_url,
    test_session_factory,
):

    url = make_url(
        test_database_url
    )

    if (
        url.database != "knowledge_test_db"
        or url.host not in {
            "127.0.0.1",
            "localhost",
        }
    ):

        pytest.fail(
            "Refusing destructive test cleanup "
            "outside the local test database"
        )

    async def clear():

        async with test_session_factory() as session:

            async with session.begin():

                await session.execute(
                    delete(Document)
                )

    asyncio.run(clear())

    yield

    asyncio.run(clear())


def register_and_login(client):

    email = (
        f"{uuid.uuid4().hex}@example.com"
    )

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": PASSWORD,
        },
    )

    assert response.status_code == 201

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": email,
            "password": PASSWORD,
        },
    )

    assert response.status_code == 200

    return {
        "Authorization": (
            f"Bearer {response.json()['access_token']}"
        )
    }


def make_pdf():

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Employees receive annual paid vacation.",
        )

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Remote work requires manager approval.",
        )

        return pdf.tobytes()


@pytest.fixture
def prepared_document(
    client,
    test_session_factory,
    clean_indexing_database,
    indexing_settings,
    fake_tokenizer,
):

    headers = register_and_login(
        client
    )

    response = client.post(
        "/api/v1/documents",
        headers=headers,
        files={
            "file": (
                "handbook.pdf",
                make_pdf(),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 202

    document_id = uuid.UUID(
        response.json()["id"]
    )

    worked = asyncio.run(
        ingest_once(
            test_session_factory,
            build_storage(),
            fake_tokenizer,
            indexing_settings,
        )
    )

    assert worked

    response = client.get(
        f"/api/v1/documents/{document_id}",
        headers=headers,
    )

    assert response.status_code == 200

    assert response.json()["status"] == "processed"

    return document_id, headers


async def read_indexed_chunks(
    session_factory,
    document_id,
):

    async with session_factory() as session:

        result = await session.scalars(
            select(Chunk)
            .where(
                Chunk.document_id == document_id
            )
            .order_by(
                Chunk.chunk_index
            )
        )

        return list(result)


def test_upload_to_ready(
    client,
    test_session_factory,
    indexing_settings,
    fake_embedding_engine,
    no_cache,
    prepared_document,
):

    document_id, headers = prepared_document

    # No published vectors before indexing.
    before = asyncio.run(
        read_indexed_chunks(
            test_session_factory,
            document_id,
        )
    )

    assert before == []

    worked = asyncio.run(
        index_once(
            test_session_factory,
            fake_embedding_engine,
            no_cache,
            indexing_settings,
        )
    )

    assert worked

    response = client.get(
        f"/api/v1/documents/{document_id}",
        headers=headers,
    )

    assert response.status_code == 200

    document = response.json()

    assert document["status"] == "ready"

    assert document["indexed_at"] is not None

    assert document["embedding_attempts"] == 1

    assert document["indexed_model"] == (
        fake_embedding_engine.model_id
    )

    chunks = asyncio.run(
        read_indexed_chunks(
            test_session_factory,
            document_id,
        )
    )

    assert len(chunks) == (
        document["chunk_count"]
    )

    assert all(
        len(chunk.embedding) == 384
        for chunk in chunks
    )

    assert all(
        chunk.embedding_model
        == fake_embedding_engine.model_id
        for chunk in chunks
    )

    assert [
        chunk.page_number
        for chunk in chunks
    ] == [1, 2]

    assert all(
        np.isclose(
            np.linalg.norm(chunk.embedding),
            1.0,
            atol=1e-4,
        )
        for chunk in chunks
    )

    other_user = register_and_login(
        client
    )

    response = client.get(
        f"/api/v1/documents/{document_id}",
        headers=other_user,
    )

    assert response.status_code == 404


def test_indexing_transaction_rolls_back(
    client,
    monkeypatch,
    test_session_factory,
    indexing_settings,
    fake_embedding_engine,
    prepared_document,
):

    document_id, headers = prepared_document

    original = (
        ChunkRepository.replace_indexed_chunks
    )

    async def broken_replace(
        self,
        *args,
        **kwargs,
    ):

        # Execute and flush real SQL first.
        await original(
            self,
            *args,
            **kwargs,
        )

        # Then simulate a failure before COMMIT.
        raise RuntimeError(
            "Simulated publication failure"
        )

    monkeypatch.setattr(
        ChunkRepository,
        "replace_indexed_chunks",
        broken_replace,
    )

    async def exercise():

        claim = await claim_next(
            test_session_factory,
            indexing_settings,
        )

        prepared = await load_prepared(
            test_session_factory,
            claim,
            indexing_settings,
        )

        vectors = (
            fake_embedding_engine.encode_passages(
                [
                    chunk.content
                    for chunk in prepared
                ]
            )
        )

        with pytest.raises(RuntimeError):

            await publish_index(
                test_session_factory,
                claim,
                prepared,
                vectors,
                indexing_settings,
            )

    asyncio.run(exercise())

    chunks = asyncio.run(
        read_indexed_chunks(
            test_session_factory,
            document_id,
        )
    )

    assert chunks == []

    response = client.get(
        f"/api/v1/documents/{document_id}",
        headers=headers,
    )

    assert response.json()["status"] == "indexing"

    assert response.json()["indexed_at"] is None


def test_expired_index_claim_is_recovered(
    test_session_factory,
    indexing_settings,
    fake_embedding_engine,
    prepared_document,
):

    document_id, _ = prepared_document

    async def exercise():

        old_claim = await claim_next(
            test_session_factory,
            indexing_settings,
        )

        assert old_claim.document_id == document_id

        prepared = await load_prepared(
            test_session_factory,
            old_claim,
            indexing_settings,
        )

        vectors = (
            fake_embedding_engine.encode_passages(
                [
                    chunk.content
                    for chunk in prepared
                ]
            )
        )

        # Simulate a worker crash and lease expiration.
        async with test_session_factory() as session:

            async with session.begin():

                await session.execute(
                    update(Document)
                    .where(
                        Document.id == document_id
                    )
                    .values(
                        lease_until=(
                            utcnow()
                            - timedelta(seconds=1)
                        )
                    )
                )

        new_claim = await claim_next(
            test_session_factory,
            indexing_settings,
        )

        assert new_claim.document_id == document_id

        assert new_claim.token != old_claim.token

        assert new_claim.attempts == 2

        assert not await publish_index(
            test_session_factory,
            old_claim,
            prepared,
            vectors,
            indexing_settings,
        )

        assert await publish_index(
            test_session_factory,
            new_claim,
            prepared,
            vectors,
            indexing_settings,
        )

    asyncio.run(exercise())


def test_delete_invalidates_indexing_claim(
    client,
    test_session_factory,
    indexing_settings,
    fake_embedding_engine,
    prepared_document,
):

    document_id, headers = prepared_document

    async def prepare():

        claim = await claim_next(
            test_session_factory,
            indexing_settings,
        )

        prepared = await load_prepared(
            test_session_factory,
            claim,
            indexing_settings,
        )

        embeddings = (
            fake_embedding_engine.encode_passages(
                [
                    chunk.content
                    for chunk in prepared
                ]
            )
        )

        return claim, prepared, embeddings

    claim, prepared, embeddings = (
        asyncio.run(prepare())
    )

    response = client.delete(
        f"/api/v1/documents/{document_id}",
        headers=headers,
    )

    assert response.status_code == 202

    assert response.json()["status"] == "deleting"

    accepted = asyncio.run(
        publish_index(
            test_session_factory,
            claim,
            prepared,
            embeddings,
            indexing_settings,
        )
    )

    assert accepted is False

    chunks = asyncio.run(
        read_indexed_chunks(
            test_session_factory,
            document_id,
        )
    )

    assert chunks == []


def test_embedding_retry_limit(
    test_session_factory,
    indexing_settings,
    prepared_document,
):

    document_id, _ = prepared_document

    async def exercise():

        maximum = (
            indexing_settings.embedding_max_attempts
        )

        for attempt in range(
            1,
            maximum + 1,
        ):

            claim = await claim_next(
                test_session_factory,
                indexing_settings,
            )

            assert claim.document_id == document_id

            assert claim.attempts == attempt

            await fail_claim(
                test_session_factory,
                claim,
                indexing_settings,
                permanent=False,
                error_message="Simulated inference error",
            )

            async with test_session_factory() as session:

                async with session.begin():

                    document = await session.get(
                        Document,
                        document_id,
                    )

                    if attempt < maximum:

                        assert document.status == "processed"

                        assert (
                            document.next_attempt_at
                            > utcnow()
                        )

                        document.next_attempt_at = (
                            utcnow()
                            - timedelta(seconds=1)
                        )

                    else:

                        assert document.status == "failed"

                        assert document.processing_token is None

        assert await claim_next(
            test_session_factory,
            indexing_settings,
        ) is None

    asyncio.run(exercise())