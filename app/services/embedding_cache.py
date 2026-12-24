import hashlib
import json
import logging

import numpy as np

from redis.exceptions import RedisError

from app.core.embedding_config import (
    document_cache_key,
)

from app.rag.embeddings import (
    InvalidEmbedding,
    InvalidEmbeddingInput,
    assert_valid_vectors,
)


logger = logging.getLogger(__name__)


class EmbeddingCache:

    def __init__(
        self,
        redis_client,
        enabled: bool = True,
        ttl_seconds: int = 3600,
    ):

        self.redis = redis_client

        self.enabled = enabled

        self.ttl_seconds = ttl_seconds

    @staticmethod
    def field_key(
        model_id: str,
        text: str,
    ) -> str:

        payload = json.dumps(
            [model_id, "passage", text],
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()

    async def get_or_embed(
        self,
        engine,
        owner_id,
        document_id,
        texts: list[str],
    ) -> np.ndarray:

        if not texts or any(
            not isinstance(text, str)
            or not text.strip()
            for text in texts
        ):

            raise InvalidEmbeddingInput(
                "Non-empty passage texts are required"
            )

        key = document_cache_key(
            owner_id,
            document_id,
        )

        fields = [
            self.field_key(
                engine.model_id,
                text,
            )
            for text in texts
        ]

        # Deduplicate identical input passages.
        unique = dict(zip(fields, texts))

        vectors_by_field = {}

        if self.enabled:

            try:

                cached = await self.redis.hmget(
                    key,
                    list(unique),
                )

                for field, value in zip(
                    unique,
                    cached,
                ):

                    if value is None:
                        continue

                    try:

                        vector = json.loads(value)

                        validated = assert_valid_vectors(
                            [vector],
                            expected_rows=1,
                            expected_dim=engine.dimension,
                        )

                        vectors_by_field[field] = (
                            validated[0]
                        )

                    except (
                        ValueError,
                        TypeError,
                    ):

                        # Treat corrupt cache values as misses.
                        continue

            except RedisError:

                logger.warning(
                    "Embedding cache read unavailable"
                )

        missing_fields = [
            field
            for field in unique
            if field not in vectors_by_field
        ]

        if missing_fields:

            missing_texts = [
                unique[field]
                for field in missing_fields
            ]

            computed = engine.encode_passages(
                missing_texts
            )

            computed = assert_valid_vectors(
                computed,
                expected_rows=len(missing_fields),
                expected_dim=engine.dimension,
            )

            new_values = {}

            for field, vector in zip(
                missing_fields,
                computed,
            ):

                vectors_by_field[field] = vector

                if self.enabled:

                    new_values[field] = json.dumps(
                        vector.tolist(),
                        allow_nan=False,
                        separators=(",", ":"),
                    )

            if self.enabled and new_values:

                try:

                    async with self.redis.pipeline(
                        transaction=True
                    ) as pipeline:

                        pipeline.hset(
                            key,
                            mapping=new_values,
                        )

                        pipeline.expire(
                            key,
                            self.ttl_seconds,
                        )

                        await pipeline.execute()

                except RedisError:

                    logger.warning(
                        "Embedding cache write unavailable"
                    )

        result = np.stack(
            [
                vectors_by_field[field]
                for field in fields
            ]
        )

        logger.info(
            "Embedding batch: input=%s unique=%s "
            "cache_hits=%s computed=%s",
            len(texts),
            len(unique),
            len(unique) - len(missing_fields),
            len(missing_fields),
        )

        return assert_valid_vectors(
            result,
            expected_rows=len(texts),
            expected_dim=engine.dimension,
        )

    async def purge(
        self,
        owner_id,
        document_id,
    ) -> None:

        try:

            await self.redis.delete(
                document_cache_key(
                    owner_id,
                    document_id,
                )
            )

        except RedisError:

            logger.warning(
                "Embedding cache cleanup unavailable"
            )