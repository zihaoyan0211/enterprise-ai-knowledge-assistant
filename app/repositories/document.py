import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document


class DocumentRepository:

    def __init__(
        self,
        session: AsyncSession,
    ):

        self.session = session

    async def list_by_owner(
        self,
        owner_id: uuid.UUID,
        limit: int = 20,
        offset: int = 0,
    ) -> list[Document]:

        statement = (
            select(Document)

            .where(
                Document.owner_id == owner_id
            )

            .order_by(
                Document.created_at.desc(),
                Document.id.desc(),
            )

            .limit(limit)

            .offset(offset)
        )

        result = await self.session.execute(
            statement
        )

        return list(
            result.scalars().all()
        )

    async def get_owned_document(
        self,
        document_id: uuid.UUID,
        owner_id: uuid.UUID,
    ) -> Document | None:

        statement = select(Document).where(
            Document.id == document_id,
            Document.owner_id == owner_id,
        )

        result = await self.session.execute(
            statement
        )

        return result.scalar_one_or_none()

    async def create(
        self,
        owner_id: uuid.UUID,
        filename: str,
        storage_key: str,
        file_type: str,
        file_size: int,
        checksum: str,
    ) -> Document:

        document = Document(
            owner_id=owner_id,
            filename=filename,
            storage_key=storage_key,
            file_type=file_type,
            file_size=file_size,
            checksum=checksum,
            status="pending",
        )

        self.session.add(document)

        await self.session.flush()

        return document

    async def lock_owned_document(
        self,
        document_id: uuid.UUID,
        owner_id: uuid.UUID,
    ) -> Document | None:

        statement = (
            select(Document)
            .where(
                Document.id == document_id,
                Document.owner_id == owner_id,
            )
            .with_for_update()
        )

        result = await self.session.execute(statement)

        return result.scalar_one_or_none()