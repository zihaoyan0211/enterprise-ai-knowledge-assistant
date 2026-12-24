import asyncio
import json
import uuid

from datetime import datetime, timezone

import numpy as np
import pytest

from sqlalchemy import delete

from app.core.config import get_settings

from app.core.embedding_config import (
    embedding_model_id,
)

from app.api.routes.search import (
    get_retrieval_models,
    get_retrieval_cache,
)

from app.models.user import User
from app.models.document import Document
from app.models.chunk import Chunk

from app.services.retrieval_cache import (
    RetrievalCache,
)


class FakeRetrievalModels:

    def __init__(
        self,
        settings,
    ):

        self.model_id = (
            embedding_model_id(settings)
        )

        self.reranker_id = (
            "fake-reranker-for-tests"
        )

    async def embed_query(
        self,
        query,
    ):

        vector = np.zeros(
            384,
            dtype=np.float32,
        )

        vector[0] = 1.0

        return vector

    async def rerank(
        self,
        query,
        candidates,
        top_k,
    ):

        ranked = [

            hit.model_copy(
                update={
                    "rerank_score": (
                        10.0
                        if "vacation" in hit.content.lower()
                        else 1.0
                    )
                }
            )

            for hit in candidates
        ]

        ranked.sort(
            key=lambda hit: -hit.rerank_score
        )

        return ranked[:top_k]


class MemoryRedis:

    def __init__(self):

        self.data = {}

    async def get(
        self,
        key,
    ):

        return self.data.get(key)

    async def set(
        self,
        key,
        value,
        ex=None,
    ):

        self.data[key] = value


@pytest.fixture
def search_runtime(client):

    models = FakeRetrievalModels(
        get_settings()
    )

    redis = MemoryRedis()

    cache = RetrievalCache(
        redis_client=redis,
        ttl_seconds=120,
    )

    app = client.app

    app.dependency_overrides[
        get_retrieval_models
    ] = lambda: models

    app.dependency_overrides[
        get_retrieval_cache
    ] = lambda: cache

    try:

        yield {
            "models": models,
            "redis": redis,
        }

    finally:

        app.dependency_overrides.pop(
            get_retrieval_models,
            None,
        )

        app.dependency_overrides.pop(
            get_retrieval_cache,
            None,
        )

def register_user(client):

    email = (
        f"{uuid.uuid4().hex}@example.com"
    )

    password = "TestPassword123!"

    response = client.post(
        "/api/v1/auth/register",

        json={
            "email": email,
            "password": password,
        },
    )

    assert response.status_code == 201

    user_id = uuid.UUID(
        response.json()["id"]
    )

    login = client.post(
        "/api/v1/auth/login",

        data={
            "username": email,
            "password": password,
        },
    )

    assert login.status_code == 200

    return {
        "id": user_id,

        "headers": {
            "Authorization": (
                f"Bearer {login.json()['access_token']}"
            )
        },
    }


@pytest.fixture
def knowledge_base(
    client,
    test_session_factory,
    search_runtime,
):

    alice = register_user(client)

    bob = register_user(client)

    model_id = (
        search_runtime["models"].model_id
    )

    async def seed():

        async with test_session_factory() as session:

            async with session.begin():

                async def add_document(
                    owner_id,
                    filename,
                    content,
                    status="ready",
                    profile=model_id,
                    file_type="pdf",
                    section=None,
                    axis=0,
                ):

                    document_id = uuid.uuid4()

                    chunk_id = uuid.uuid4()

                    doc = Document(
                        id=document_id,

                        owner_id=owner_id,

                        filename=filename,

                        storage_key=(
                            f"{document_id.hex}.{file_type}"
                        ),

                        file_type=file_type,

                        file_size=100,

                        checksum="a" * 64,

                        status=status,

                        chunk_count=1,

                        indexed_model=profile,

                        indexed_at=datetime.now(
                            timezone.utc
                        ),
                    )

                    session.add(doc)

                    await session.flush()

                    vector = [
                        0.0
                    ] * 384

                    vector[axis] = 1.0

                    session.add(
                        Chunk(
                            id=chunk_id,

                            document_id=document_id,

                            chunk_index=0,

                            content=content,

                            page_number=(
                                1
                                if file_type == "pdf"
                                else None
                            ),

                            section=section,

                            embedding=vector,

                            embedding_model=profile,
                        )
                    )

                    return {
                        "document_id": str(document_id),
                        "chunk_id": str(chunk_id),
                    }

                own = await add_document(
                    alice["id"],

                    "vacation.pdf",

                    "Employees receive 15 vacation days.",
                )

                remote = await add_document(
                    alice["id"],

                    "remote.docx",

                    "Remote work requires approval.",

                    file_type="docx",

                    section="Remote Work",

                    axis=1,
                )

                foreign = await add_document(
                    bob["id"],

                    "private.pdf",

                    "PRIVATE_BOB: 30 vacation days.",
                )

                await add_document(
                    alice["id"],

                    "pending.pdf",

                    "UNREADY: vacation policy.",

                    status="processed",
                )

                await add_document(
                    alice["id"],

                    "old.pdf",

                    "OLD_MODEL: vacation policy.",

                    profile="incompatible-model",
                )

                await add_document(
                    alice["id"],

                    "deleted.pdf",

                    "DELETING: vacation policy.",

                    status="deleting",
                )

                return {
                    "alice": alice,

                    "bob": bob,

                    "own": own,

                    "remote": remote,

                    "foreign": foreign,
                }

    scenario = asyncio.run(
        seed()
    )

    try:

        yield scenario

    finally:

        async def cleanup():

            async with test_session_factory() as session:

                async with session.begin():

                    await session.execute(
                        delete(User).where(
                            User.id.in_([
                                alice["id"],
                                bob["id"],
                            ])
                        )
                    )

        asyncio.run(cleanup())


@pytest.mark.parametrize(
    "mode",
    [
        "semantic",

        "keyword",

        "hybrid",

        "hybrid_rerank",
    ],
)
def test_search_modes_are_authorized(
    client,
    knowledge_base,
    mode,
):

    scenario = knowledge_base

    response = client.post(
        "/api/v1/search",

        headers=(
            scenario["alice"]["headers"]
        ),

        json={
            "query": "vacation",

            "mode": mode,

            "top_k": 5,

            "use_cache": False,
        },
    )

    assert response.status_code == 200

    hits = response.json()["results"]

    assert any(
        hit["chunk_id"]
        == scenario["own"]["chunk_id"]

        for hit in hits
    )

    allowed_ids = {
        scenario["own"]["chunk_id"],

        scenario["remote"]["chunk_id"],
    }

    assert all(
        hit["chunk_id"] in allowed_ids

        for hit in hits
    )

    assert [
        hit["rank"]
        for hit in hits
    ] == list(
        range(1, len(hits) + 1)
    )


def test_document_filter_cannot_bypass_ownership(
    client,
    knowledge_base,
):

    response = client.post(
        "/api/v1/search",

        headers=(
            knowledge_base["alice"]["headers"]
        ),

        json={
            "query": "vacation",

            "mode": "semantic",

            "filters": {
                "document_ids": [
                    knowledge_base["foreign"][
                        "document_id"
                    ]
                ]
            },
        },
    )

    assert response.status_code == 200

    assert response.json()["results"] == []


def test_filetype_and_section_filter(
    client,
    knowledge_base,
):

    response = client.post(
        "/api/v1/search",

        headers=(
            knowledge_base["alice"]["headers"]
        ),

        json={
            "query": "remote work",

            "mode": "semantic",

            "filters": {
                "file_type": "docx",

                "section": "Remote Work",
            },
        },
    )

    assert response.status_code == 200

    results = response.json()["results"]

    assert len(results) == 1

    assert results[0]["document_id"] == (
        knowledge_base["remote"][
            "document_id"
        ]
    )


def test_empty_document_filter(
    client,
    knowledge_base,
):

    response = client.post(
        "/api/v1/search",

        headers=(
            knowledge_base["alice"]["headers"]
        ),

        json={
            "query": "vacation",

            "mode": "semantic",

            "filters": {
                "document_ids": []
            },
        },
    )

    assert response.status_code == 200

    assert response.json()["results"] == []


def test_cache_invalidation_after_delete(
    client,
    knowledge_base,
):

    scenario = knowledge_base

    headers = scenario["alice"]["headers"]

    payload = {
        "query": "vacation",

        "mode": "keyword",

        "use_cache": True,
    }

    first = client.post(
        "/api/v1/search",
        headers=headers,
        json=payload,
    )

    assert first.status_code == 200

    assert first.json()["cache_hit"] is False

    second = client.post(
        "/api/v1/search",
        headers=headers,
        json=payload,
    )

    assert second.json()["cache_hit"] is True

    document_id = (
        scenario["own"]["document_id"]
    )

    deleted = client.delete(
        f"/api/v1/documents/{document_id}",

        headers=headers,
    )

    assert deleted.status_code == 202

    third = client.post(
        "/api/v1/search",
        headers=headers,
        json=payload,
    )

    assert third.status_code == 200

    assert third.json()["cache_hit"] is False

    assert all(
        hit["document_id"] != document_id

        for hit in third.json()["results"]
    )


def test_foreign_cached_reference_is_rejected(
    client,
    knowledge_base,
    search_runtime,
):

    headers = (
        knowledge_base["alice"]["headers"]
    )

    payload = {
        "query": "vacation",

        "mode": "keyword",

        "use_cache": True,
    }

    first = client.post(
        "/api/v1/search",

        headers=headers,

        json=payload,
    )

    assert first.status_code == 200

    redis = search_runtime["redis"]

    # Simulate an incorrect or contaminated cache entry.
    key = next(
        iter(redis.data)
    )

    redis.data[key] = json.dumps([
        {
            "chunk_id": knowledge_base[
                "foreign"
            ]["chunk_id"],

            "keyword_score": 99.0,
        }
    ])

    response = client.post(
        "/api/v1/search",

        headers=headers,

        json=payload,
    )

    assert response.status_code == 200

    assert response.json()["cache_hit"] is False

    assert all(
        hit["chunk_id"]
        != knowledge_base["foreign"]["chunk_id"]

        for hit in response.json()["results"]
    )


def test_hnsw_mode_respects_scope(
    client,
    knowledge_base,
):

    response = client.post(
        "/api/v1/search",

        headers=(
            knowledge_base["alice"]["headers"]
        ),

        json={
            "query": "vacation",

            "mode": "semantic",

            "vector_mode": "hnsw",

            "top_k": 5,

            "use_cache": False,
        },
    )

    assert response.status_code == 200

    allowed_ids = {
        knowledge_base["own"]["chunk_id"],

        knowledge_base["remote"]["chunk_id"],
    }

    assert all(
        hit["chunk_id"] in allowed_ids

        for hit in response.json()["results"]
    )


def test_search_requires_authentication(
    client,
    search_runtime,
):

    response = client.post(
        "/api/v1/search",

        json={
            "query": "vacation"
        },
    )

    assert response.status_code == 401


def test_invalid_top_k(
    client,
    knowledge_base,
):

    response = client.post(
        "/api/v1/search",

        headers=(
            knowledge_base["alice"]["headers"]
        ),

        json={
            "query": "vacation",

            "top_k": 500,
        },
    )

    assert response.status_code == 422