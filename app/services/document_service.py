import uuid

from datetime import datetime, timezone

from fastapi import UploadFile

from sqlalchemy.ext.asyncio import AsyncSession

from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings

from app.models.document import Document

from app.repositories.document import DocumentRepository

from app.storage.local import LocalStorage


class DocumentNotFound(Exception):
    pass


def build_storage() -> LocalStorage:

    settings = get_settings()

    return LocalStorage(
        root=settings.upload_dir,

        max_bytes=(
            settings.max_upload_mb
            * 1024 * 1024
        ),

        max_docx_uncompressed_bytes=(
            settings.max_docx_uncompressed_mb
            * 1024 * 1024
        ),
    )


class DocumentService:

    def __init__(
        self,
        session: AsyncSession,
    ):

        self.session = session

        self.repository = DocumentRepository(session)

        self.storage = build_storage()

    async def upload(
        self,
        file: UploadFile,
        owner_id: uuid.UUID,
    ) -> Document:

        await file.seek(0)

        stored_file = await run_in_threadpool(
            self.storage.save,
            file.filename or "",
            file.file,
        )

        try:

            document = await self.repository.create(
                owner_id=owner_id,
                filename=stored_file.filename,
                storage_key=stored_file.storage_key,
                file_type=stored_file.file_type,
                file_size=stored_file.file_size,
                checksum=stored_file.checksum,
            )

        except Exception:

            await self.session.rollback()

            await run_in_threadpool(
                self.storage.delete,
                stored_file.storage_key,
            )

            raise

        # Commit both document metadata and queue state
        # On an ambiguous commit failure, retain the file
        await self.session.commit()

        return document

    async def request_delete(
        self,
        document_id: uuid.UUID,
        owner_id: uuid.UUID,
    ) -> Document:

        document = await (
            self.repository.lock_owned_document(
                document_id,
                owner_id,
            )
        )

        if document is None:

            raise DocumentNotFound()

        document.status = "deleting"

        document.processing_token = None

        document.lease_until = None

        document.next_attempt_at = datetime.now(timezone.utc)

        document.error_message = None

        await self.session.commit()

        return document