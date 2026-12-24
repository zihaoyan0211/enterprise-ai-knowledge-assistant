import asyncio
import logging
import uuid

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import (
    select,
    and_,
    or_,
)

from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.core.logging import configure_logging

from app.core.embedding_config import (
    tokenizer_model_id,
    embedding_model_id,
    validate_embedding_config,
)

from app.db.session import (
    AsyncSessionLocal,
    engine,
)

from app.db.redis_client import redis_client

from app.models.document import Document

from app.repositories.chunk import ChunkRepository

from app.rag.embeddings import (
    EmbeddingEngine,
    InvalidEmbedding,
    InvalidEmbeddingInput,
    assert_valid_vectors,
)

from app.services.embedding_cache import (
    EmbeddingCache,
)


logger = logging.getLogger(__name__)


class IndexingError(Exception):
    """Non-retryable indexing error."""


def utcnow():

    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class EmbeddingClaim:

    document_id: uuid.UUID

    owner_id: uuid.UUID

    token: uuid.UUID

    attempts: int

    chunk_count: int


async def claim_next(
    session_factory,
    settings,
) -> EmbeddingClaim | None:

    now = utcnow()

    async with session_factory() as session:

        async with session.begin():

            statement = (
                select(Document)

                .where(
                    or_(
                        and_(
                            Document.status == "processed",

                            Document.next_attempt_at <= now,
                        ),

                        and_(
                            Document.status == "indexing",

                            or_(
                                Document.lease_until <= now,

                                Document.lease_until.is_(None),
                            ),
                        ),
                    )
                )

                .order_by(
                    Document.next_attempt_at,
                    Document.created_at,
                    Document.id,
                )

                .limit(1)

                .with_for_update(
                    skip_locked=True
                )
            )

            document = await session.scalar(
                statement
            )

            if document is None:

                return None

            if document.embedding_attempts >= (
                settings.embedding_max_attempts
            ):

                document.status = "failed"

                document.error_message = (
                    "Embedding retry limit exceeded"
                )

                document.processing_token = None

                document.lease_until = None

                return None

            token = uuid.uuid4()

            document.status = "indexing"

            document.embedding_attempts += 1

            document.processing_token = token

            document.lease_until = (
                now + timedelta(
                    seconds=settings.embedding_lease_seconds
                )
            )

            document.error_message = None

            claim = EmbeddingClaim(
                document_id=document.id,
                owner_id=document.owner_id,
                token=token,
                attempts=document.embedding_attempts,
                chunk_count=document.chunk_count,
            )

        return claim


async def load_prepared(
    session_factory,
    claim: EmbeddingClaim,
    settings,
):

    async with session_factory() as session:

        document = await session.get(
            Document,
            claim.document_id,
        )

        if (
            document is None
            or document.status != "indexing"
            or document.processing_token != claim.token
            or document.owner_id != claim.owner_id
        ):

            return None

        repository = ChunkRepository(
            session
        )

        prepared = await (
            repository.list_prepared_chunks(
                claim.document_id
            )
        )

        if not prepared:

            raise IndexingError(
                "No prepared chunks found"
            )

        if len(prepared) != claim.chunk_count:

            raise IndexingError(
                "Prepared chunk count mismatch"
            )

        expected_indices = list(
            range(claim.chunk_count)
        )

        actual_indices = [
            chunk.chunk_index
            for chunk in prepared
        ]

        if actual_indices != expected_indices:

            raise IndexingError(
                "Prepared chunk indices are inconsistent"
            )

        expected_tokenizer = tokenizer_model_id(
            settings
        )

        if any(
            chunk.tokenizer_model != expected_tokenizer
            for chunk in prepared
        ):

            raise IndexingError(
                "Tokenizer revision mismatch; "
                "document must be reprocessed"
            )

        return prepared


async def publish_index(
    session_factory,
    claim: EmbeddingClaim,
    prepared,
    embeddings,
    settings,
) -> bool:

    profile = embedding_model_id(
        settings
    )

    if len(prepared) != claim.chunk_count:

        raise IndexingError(
            "Chunk count changed before publication"
        )

    if any(
        chunk.document_id != claim.document_id
        for chunk in prepared
    ):

        raise IndexingError(
            "Chunk document ownership mismatch"
        )

    expected_indices = list(range(len(prepared)))

    if [
        chunk.chunk_index
        for chunk in prepared
    ] != expected_indices:

        raise IndexingError(
            "Invalid chunk ordering"
        )

    if any(
        chunk.tokenizer_model
        != tokenizer_model_id(settings)
        for chunk in prepared
    ):

        raise IndexingError(
            "Tokenizer revision mismatch"
        )

    vectors = assert_valid_vectors(
        embeddings,
        expected_rows=len(prepared),
        expected_dim=settings.embedding_dim,
    )

    async with session_factory() as session:

        async with session.begin():

            statement = (
                select(Document)

                .where(
                    Document.id == claim.document_id
                )

                .with_for_update()
            )

            document = await session.scalar(
                statement
            )

            if (
                document is None
                or document.status != "indexing"
                or document.processing_token != claim.token
                or document.owner_id != claim.owner_id
            ):

                return False

            if document.chunk_count != len(prepared):

                raise IndexingError(
                    "Document chunk count mismatch"
                )

            repository = ChunkRepository(
                session
            )

            await repository.replace_indexed_chunks(
                document_id=document.id,
                prepared_chunks=prepared,
                embeddings=vectors,
                model_id=profile,
            )

            document.status = "ready"

            document.indexed_at = utcnow()

            document.indexed_model = profile

            document.error_message = None

            document.processing_token = None

            document.lease_until = None

    return True


async def fail_claim(
    session_factory,
    claim: EmbeddingClaim,
    settings,
    permanent: bool,
    error_message: str,
) -> None:

    async with session_factory() as session:

        async with session.begin():

            statement = (
                select(Document)

                .where(
                    Document.id == claim.document_id
                )

                .with_for_update()
            )

            document = await session.scalar(
                statement
            )

            if (
                document is None
                or document.status != "indexing"
                or document.processing_token != claim.token
            ):

                return

            document.error_message = error_message

            document.processing_token = None

            document.lease_until = None

            if (
                permanent
                or document.embedding_attempts
                >= settings.embedding_max_attempts
            ):

                document.status = "failed"

            else:

                document.status = "processed"

                delay = min(
                    300,
                    15 * (
                        2 ** (
                            document.embedding_attempts - 1
                        )
                    ),
                )

                document.next_attempt_at = (
                    utcnow()
                    + timedelta(seconds=delay)
                )


async def run_once(
    session_factory,
    embedding_engine,
    cache,
    settings,
) -> bool:

    claim = await claim_next(
        session_factory,
        settings,
    )

    if claim is None:

        return False

    logger.info(
        "Indexing document=%s attempt=%s",
        claim.document_id,
        claim.attempts,
    )

    try:

        prepared = await load_prepared(
            session_factory,
            claim,
            settings,
        )

        if prepared is None:

            return True

        texts = [
            chunk.content
            for chunk in prepared
        ]

        if embedding_engine.model_id != (
            embedding_model_id(settings)
        ):

            raise IndexingError(
                "Embedding model profile mismatch"
            )

        embeddings = await cache.get_or_embed(
            engine=embedding_engine,
            owner_id=claim.owner_id,
            document_id=claim.document_id,
            texts=texts,
        )

        accepted = await publish_index(
            session_factory,
            claim,
            prepared,
            embeddings,
            settings,
        )

    except (
        IndexingError,
        InvalidEmbedding,
        InvalidEmbeddingInput,
    ):

        await fail_claim(
            session_factory,
            claim,
            settings,
            permanent=True,
            error_message="Invalid indexing data or configuration",
        )

        await cache.purge(
            claim.owner_id,
            claim.document_id,
        )

        return True

    except SQLAlchemyError:

        # Let the lease recover an ambiguous DB outcome.
        raise

    except Exception as exc:

        logger.warning(
            "Embedding execution failed: document=%s type=%s",
            claim.document_id,
            type(exc).__name__,
        )

        await fail_claim(
            session_factory,
            claim,
            settings,
            permanent=False,
            error_message="Embedding execution failed",
        )

        return True

    # Best-effort cleanup, after publication or stale result.
    await cache.purge(
        claim.owner_id,
        claim.document_id,
    )

    if accepted:

        logger.info(
            "Index published: document=%s chunks=%s device=%s",
            claim.document_id,
            len(prepared),
            embedding_engine.device,
        )

    else:

        logger.info(
            "Stale index result rejected: document=%s",
            claim.document_id,
        )

    return True


async def main():

    configure_logging()

    settings = get_settings()

    validate_embedding_config(
        settings
    )

    embedding_engine = EmbeddingEngine(
        settings
    )

    cache = EmbeddingCache(
        redis_client=redis_client,
        enabled=settings.embedding_cache_enabled,
        ttl_seconds=settings.embedding_cache_ttl_seconds,
    )

    logger.info(
        "Embedding worker started: device=%s",
        embedding_engine.device,
    )

    try:

        while True:

            try:

                worked = await run_once(
                    AsyncSessionLocal,
                    embedding_engine,
                    cache,
                    settings,
                )

                if not worked:

                    await asyncio.sleep(
                        settings.embedding_poll_seconds
                    )

            except SQLAlchemyError:

                logger.warning(
                    "Embedding worker database operation failed"
                )

                await asyncio.sleep(5)

    finally:

        await redis_client.aclose()

        await engine.dispose()


if __name__ == "__main__":

    asyncio.run(main())