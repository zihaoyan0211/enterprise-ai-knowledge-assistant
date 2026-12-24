import asyncio
import uuid

from unittest.mock import AsyncMock

from redis.exceptions import ConnectionError

from app.schemas.search import (
    SearchRequest,
    RankedRef,
)

from app.services.retrieval_cache import (
    RetrievalCache,
    build_retrieval_cache_key,
)


def make_key(
    owner,
    corpus="version-a",
    model="embedding-a",
    mode="hybrid",
):

    return build_retrieval_cache_key(
        owner_id=owner,

        request=SearchRequest(
            query="annual vacation",
            mode=mode,
        ),

        corpus_signature=corpus,

        model_id=model,

        reranker_id=None,

        parameters={
            "candidate_k": 20
        },
    )


def test_cache_owner_isolation():

    assert make_key(
        uuid.UUID(int=1)
    ) != make_key(
        uuid.UUID(int=2)
    )


def test_cache_corpus_invalidation():

    owner = uuid.uuid4()

    assert make_key(
        owner,
        corpus="old",
    ) != make_key(
        owner,
        corpus="new",
    )


def test_cache_model_invalidation():

    owner = uuid.uuid4()

    assert make_key(
        owner,
        model="model-a",
    ) != make_key(
        owner,
        model="model-b",
    )


def test_cache_mode_isolation():

    owner = uuid.uuid4()

    assert make_key(
        owner,
        mode="semantic",
    ) != make_key(
        owner,
        mode="keyword",
    )


def test_cache_contains_only_rank_references():

    async def exercise():

        redis = AsyncMock()

        cache = RetrievalCache(
            redis,
            ttl_seconds=120,
        )

        refs = [
            RankedRef(
                chunk_id=uuid.uuid4(),

                semantic_score=0.9,
            )
        ]

        await cache.set(
            "test-key",
            refs,
        )

        args = redis.set.await_args

        payload = args.args[1]

        assert b"chunk_id" in payload

        assert b"content" not in payload

        assert args.kwargs["ex"] == 120

        redis.get.return_value = payload

        result = await cache.get(
            "test-key",
            top_k=5,
        )

        assert result == refs

    asyncio.run(exercise())


def test_corrupt_cache_falls_back():

    async def exercise():

        redis = AsyncMock()

        redis.get.return_value = (
            "invalid JSON"
        )

        cache = RetrievalCache(redis)

        assert await cache.get(
            "test-key",
            top_k=5,
        ) is None

    asyncio.run(exercise())


def test_redis_connection_failure():

    async def exercise():

        redis = AsyncMock()

        redis.get.side_effect = (
            ConnectionError(
                "Redis unavailable"
            )
        )

        cache = RetrievalCache(redis)

        assert await cache.get(
            "test-key",
            top_k=5,
        ) is None

    asyncio.run(exercise())