import asyncio
import logging
import uuid

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import (
    select,
    delete,
    and_,
    or_,
)

from sqlalchemy.exc import SQLAlchemyError

from transformers import AutoTokenizer

from redis.exceptions import RedisError

from app.db.redis_client import redis_client

from app.core.embedding_config import (
    document_cache_key,
)

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.embedding_config import (
    tokenizer_model_id,
)

from app.db.session import (
    AsyncSessionLocal,
    engine,
)

from app.models.document import Document
from app.models.prepared_chunk import PreparedChunk

from app.rag.types import ProcessingError
from app.rag.parser import DocumentParser
from app.rag.chunker import TokenChunker

from app.services.document_service import build_storage


logger = logging.getLogger(__name__)


def utcnow():

    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class IngestionClaim:

    document_id: uuid.UUID

    storage_key: str

    file_type: str

    token: uuid.UUID

    attempts: int


async def claim_next(
    session_factory,
    settings,
) -> IngestionClaim | None:

    now = utcnow()

    async with session_factory() as session:

        async with session.begin():

            statement = (
                select(Document)

                .where(
                    or_(
                        and_(
                            Document.status == "pending",
                            Document.next_attempt_at <= now,
                        ),
                        and_(
                            Document.status == "processing",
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

            if document.attempts >= (
                settings.ingestion_max_attempts
            ):

                document.status = "failed"

                document.error_message = (
                    "Processing retry limit exceeded"
                )

                document.processing_token = None

                document.lease_until = None

                return None

            token = uuid.uuid4()

            document.status = "processing"

            document.attempts += 1

            document.processing_token = token

            document.lease_until = (
                now + timedelta(
                    seconds=settings.ingestion_lease_seconds
                )
            )

            document.error_message = None

            claim = IngestionClaim(
                document_id=document.id,
                storage_key=document.storage_key,
                file_type=document.file_type,
                token=token,
                attempts=document.attempts,
            )

        return claim


def prepare_document(
    claim,
    storage,
    tokenizer,
    settings,
):

    path = storage.resolve_key(
        claim.storage_key
    )

    parser = DocumentParser(
        max_pdf_pages=settings.max_pdf_pages,
        max_document_chars=settings.max_document_chars,
    )

    blocks = parser.parse(
        path=path,
        file_type=claim.file_type,
    )

    chunker = TokenChunker(
        tokenizer=tokenizer,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    return chunker.split(blocks)


async def complete_claim(
    session_factory,
    claim,
    drafts,
    settings,
) -> bool:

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
                or document.status != "processing"
                or document.processing_token != claim.token
            ):

                return False

            # Replace any previous staging results.
            await session.execute(
                delete(PreparedChunk).where(
                    PreparedChunk.document_id
                    == claim.document_id
                )
            )

            records = [

                PreparedChunk(
                    document_id=claim.document_id,
                    chunk_index=draft.chunk_index,
                    content=draft.content,
                    page_number=draft.page_number,
                    section=draft.section,
                    token_count=draft.token_count,
                    tokenizer_model=tokenizer_model_id(settings),
                    metadata_=draft.metadata,
                )

                for draft in drafts
            ]

            session.add_all(records)

            document.status = "processed"

            document.chunk_count = len(records)

            document.processed_at = utcnow()

            document.error_message = None

            document.processing_token = None

            document.lease_until = None

    return True


async def fail_claim(
    session_factory,
    claim,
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
                or document.status != "processing"
                or document.processing_token != claim.token
            ):

                return

            document.error_message = error_message

            document.processing_token = None

            document.lease_until = None

            if (
                permanent
                or document.attempts
                >= settings.ingestion_max_attempts
            ):

                document.status = "failed"

            else:

                delay_seconds = min(
                    300,
                    15 * (2 ** (document.attempts - 1)),
                )

                document.status = "pending"

                document.next_attempt_at = (
                    utcnow()
                    + timedelta(seconds=delay_seconds)
                )


async def cleanup_next(
    session_factory,
    storage,
    cache_client=None,
) -> bool:

    async with session_factory() as session:

        async with session.begin():

            statement = (
                select(Document)

                .where(
                    Document.status == "deleting",
                    Document.next_attempt_at <= utcnow(),
                )

                .order_by(
                    Document.next_attempt_at,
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

                return False

            try:

                await asyncio.to_thread(
                    storage.delete,
                    document.storage_key,
                )

            except (OSError, ValueError):

                logger.warning(
                    "File cleanup failed: document=%s",
                    document.id,
                )

                document.error_message = (
                    "File cleanup pending retry"
                )

                document.next_attempt_at = (
                    utcnow()
                    + timedelta(seconds=60)
                )

                return True

            if cache_client is not None:

                try:

                    await cache_client.delete(
                        document_cache_key(
                            document.owner_id,
                            document.id,
                        )
                    )

                except RedisError:

                    logger.warning(
                        "Document embedding cache cleanup deferred"
                    )

            await session.delete(document)

    return True


async def run_once(
    session_factory,
    storage,
    tokenizer,
    settings,
    cache_client=None,
) -> bool:

    # Prioritize document deletion.
    cleaned = await cleanup_next(
        session_factory,
        storage,
        cache_client=cache_client,
    )

    if cleaned:

        return True

    claim = await claim_next(
        session_factory,
        settings,
    )

    if claim is None:

        return False

    logger.info(
        "Processing document=%s attempt=%s",
        claim.document_id,
        claim.attempts,
    )

    try:

        drafts = prepare_document(
            claim,
            storage,
            tokenizer,
            settings,
        )

    except ProcessingError as exc:

        await fail_claim(
            session_factory,
            claim,
            settings,
            permanent=True,
            error_message=str(exc),
        )

        return True

    except Exception as exc:

        logger.warning(
            "Processing failed: document=%s error_type=%s",
            claim.document_id,
            type(exc).__name__,
        )

        await fail_claim(
            session_factory,
            claim,
            settings,
            permanent=False,
            error_message="Document processing failed",
        )

        return True

    accepted = await complete_claim(
        session_factory,
        claim,
        drafts,
        settings,
    )

    if accepted:

        logger.info(
            "Document processed: id=%s chunks=%s",
            claim.document_id,
            len(drafts),
        )

    else:

        logger.info(
            "Stale result discarded: document=%s",
            claim.document_id,
        )

    return True


async def main():

    configure_logging()

    settings = get_settings()

    if (
        settings.ingestion_max_attempts < 1
        or settings.ingestion_lease_seconds <= 0
        or settings.ingestion_poll_seconds <= 0
    ):

        raise ValueError(
            "Invalid ingestion worker configuration"
        )

    storage = build_storage()

    tokenizer_model_id(settings)

    tokenizer = AutoTokenizer.from_pretrained(
        settings.embedding_model,
        revision=settings.embedding_revision,
        use_fast=True,
        trust_remote_code=False,
    )

    # Fail early if chunk configuration is invalid.
    TokenChunker(
        tokenizer=tokenizer,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    logger.info("Ingestion worker started")

    try:

        while True:

            try:

                worked = await run_once(
                    AsyncSessionLocal,
                    storage,
                    tokenizer,
                    settings,
                    cache_client=redis_client,
                )

                if not worked:

                    await asyncio.sleep(
                        settings.ingestion_poll_seconds
                    )

            except SQLAlchemyError:

                logger.warning(
                    "Worker database operation failed"
                )

                await asyncio.sleep(5)

    finally:

        await redis_client.aclose()

        await engine.dispose()


if __name__ == "__main__":

    asyncio.run(main())