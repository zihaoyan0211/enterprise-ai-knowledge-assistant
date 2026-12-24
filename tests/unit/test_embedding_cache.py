import asyncio
import uuid

from unittest.mock import AsyncMock

import numpy as np

from redis.exceptions import ConnectionError

from app.services.embedding_cache import (
    EmbeddingCache,
)


class MemoryPipeline:

    def __init__(self, redis):

        self.redis = redis

        self.operations = []

    async def __aenter__(self):

        return self

    async def __aexit__(
        self,
        *args,
    ):

        return False

    def hset(self, key, mapping):

        self.operations.append(
            ("hset", key, mapping)
        )

        return self

    def expire(self, key, seconds):

        self.operations.append(
            ("expire", key, seconds)
        )

        return self

    async def execute(self):

        for operation, key, value in self.operations:

            if operation == "hset":

                self.redis.data.setdefault(
                    key,
                    {},
                ).update(value)

            elif operation == "expire":

                self.redis.ttl[key] = value


class MemoryRedis:

    def __init__(self):

        self.data = {}

        self.ttl = {}

    async def hmget(self, key, fields):

        record = self.data.get(
            key,
            {},
        )

        return [
            record.get(field)
            for field in fields
        ]

    def pipeline(
        self,
        transaction=True,
    ):

        return MemoryPipeline(self)

    async def delete(self, key):

        self.data.pop(key, None)

        self.ttl.pop(key, None)


class FakeEngine:

    dimension = 384

    model_id = "test-model@revision-a"

    def __init__(self):

        self.calls = []

    def encode_passages(self, texts):

        self.calls.append(
            list(texts)
        )

        vectors = np.zeros(
            (len(texts), 384),
            dtype=np.float32,
        )

        for i, text in enumerate(texts):

            position = (
                sum(text.encode("utf-8"))
                % 384
            )

            vectors[i, position] = 1.0

        return vectors


def test_cache_reuses_vectors():

    async def test():

        redis = MemoryRedis()

        encoder = FakeEngine()

        cache = EmbeddingCache(redis)

        owner_id = uuid.uuid4()

        document_id = uuid.uuid4()

        first = await cache.get_or_embed(
            encoder,
            owner_id,
            document_id,
            ["A", "B", "A"],
        )

        second = await cache.get_or_embed(
            encoder,
            owner_id,
            document_id,
            ["A", "B", "A"],
        )

        assert encoder.calls == [
            ["A", "B"]
        ]

        np.testing.assert_array_equal(
            first,
            second,
        )

        np.testing.assert_array_equal(
            first[0],
            first[2],
        )

    asyncio.run(test())


def test_cache_isolated_by_document():

    async def test():

        encoder = FakeEngine()

        cache = EmbeddingCache(
            MemoryRedis()
        )

        owner_id = uuid.uuid4()

        first_doc = uuid.uuid4()

        second_doc = uuid.uuid4()

        await cache.get_or_embed(
            encoder,
            owner_id,
            first_doc,
            ["Same content"],
        )

        await cache.get_or_embed(
            encoder,
            owner_id,
            second_doc,
            ["Same content"],
        )

        assert len(encoder.calls) == 2

    asyncio.run(test())


def test_cache_model_version_isolation():

    async def test():

        encoder = FakeEngine()

        cache = EmbeddingCache(
            MemoryRedis()
        )

        owner_id = uuid.uuid4()

        document_id = uuid.uuid4()

        await cache.get_or_embed(
            encoder,
            owner_id,
            document_id,
            ["Company policy"],
        )

        encoder.model_id = (
            "test-model@revision-b"
        )

        await cache.get_or_embed(
            encoder,
            owner_id,
            document_id,
            ["Company policy"],
        )

        assert len(encoder.calls) == 2

    asyncio.run(test())


def test_redis_failure_does_not_block_embedding():

    async def test():

        redis = AsyncMock()

        redis.hmget.side_effect = (
            ConnectionError("Redis unavailable")
        )

        encoder = FakeEngine()

        # Explicitly configure the pipeline factory.
        from unittest.mock import MagicMock

        redis.pipeline = MagicMock(
            side_effect=ConnectionError(
                "Redis unavailable"
            )
        )

        cache = EmbeddingCache(redis)

        vectors = await cache.get_or_embed(
            encoder,
            uuid.uuid4(),
            uuid.uuid4(),
            ["Example content"],
        )

        assert vectors.shape == (1, 384)

    asyncio.run(test())


def test_cache_purge():

    async def test():

        redis = MemoryRedis()

        encoder = FakeEngine()

        cache = EmbeddingCache(redis)

        owner_id = uuid.uuid4()

        document_id = uuid.uuid4()

        await cache.get_or_embed(
            encoder,
            owner_id,
            document_id,
            ["Policy"],
        )

        assert len(redis.data) == 1

        await cache.purge(
            owner_id,
            document_id,
        )

        assert redis.data == {}

    asyncio.run(test())