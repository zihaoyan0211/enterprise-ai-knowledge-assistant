import hashlib
import json
import logging
import uuid

from pydantic import TypeAdapter

from redis.exceptions import RedisError

from app.schemas.search import (
    RankedRef,
    SearchRequest,
)


logger = logging.getLogger(__name__)


ranked_adapter = TypeAdapter(
    list[RankedRef]
)


def build_retrieval_cache_key(
    owner_id: uuid.UUID,
    request: SearchRequest,
    corpus_signature: str,
    model_id: str,
    reranker_id: str | None,
    parameters: dict,
) -> str:

    payload = {
        "request": request.model_dump(
            mode="json",
            exclude={"use_cache"},
        ),

        "corpus": corpus_signature,

        "embedding": model_id,

        "reranker": reranker_id,

        "parameters": parameters,
    }

    encoded = json.dumps(
        payload,

        sort_keys=True,

        ensure_ascii=False,

        separators=(",", ":"),
    )

    digest = hashlib.sha256(
        encoded.encode("utf-8")
    ).hexdigest()

    return (
        f"retrieval:v1:{owner_id}:{digest}"
    )


class RetrievalCache:

    def __init__(
        self,
        redis_client,
        enabled: bool = True,
        ttl_seconds: int = 120,
    ):

        self.redis = redis_client

        self.enabled = enabled

        self.ttl_seconds = ttl_seconds

    async def get(
        self,
        key: str,
        top_k: int,
    ) -> list[RankedRef] | None:

        if not self.enabled:

            return None

        try:

            payload = await self.redis.get(
                key
            )

            if payload is None:

                return None

            refs = ranked_adapter.validate_json(
                payload
            )

            identifiers = [
                ref.chunk_id
                for ref in refs
            ]

            if (
                len(refs) > top_k
                or len(set(identifiers))
                != len(identifiers)
            ):

                return None

            return refs

        except (
            RedisError,
            ValueError,
            TypeError,
        ):

            logger.warning(
                "Retrieval cache miss or unavailable"
            )

            return None

    async def set(
        self,
        key: str,
        refs: list[RankedRef],
    ):

        if not self.enabled:

            return

        payload = ranked_adapter.dump_json(
            refs
        )

        try:

            await self.redis.set(
                key,
                payload,
                ex=self.ttl_seconds,
            )

        except RedisError:

            logger.warning(
                "Retrieval cache write unavailable"
            )