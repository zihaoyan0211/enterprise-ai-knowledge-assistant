import uuid

from sqlalchemy import delete, select

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chunk import Chunk

from app.models.prepared_chunk import PreparedChunk


class ChunkRepository:

    def __init__(
        self,
        session: AsyncSession,
    ):

        self.session = session

    async def list_prepared_chunks(
        self,
        document_id: uuid.UUID,
    ) -> list[PreparedChunk]:

        statement = (
            select(PreparedChunk)

            .where(
                PreparedChunk.document_id
                == document_id
            )

            .order_by(
                PreparedChunk.chunk_index
            )
        )

        result = await self.session.scalars(
            statement
        )

        return list(result)

    async def replace_indexed_chunks(
        self,
        document_id: uuid.UUID,
        prepared_chunks: list[PreparedChunk],
        embeddings,
        model_id: str,
    ) -> None:

        if not prepared_chunks:

            raise ValueError(
                "Cannot publish an empty index"
            )

        if len(prepared_chunks) != len(embeddings):

            raise ValueError(
                "Chunk and embedding counts differ"
            )

        await self.session.execute(
            delete(Chunk).where(
                Chunk.document_id == document_id
            )
        )

        records = [

            Chunk(
                document_id=document_id,

                chunk_index=prepared.chunk_index,

                content=prepared.content,

                page_number=prepared.page_number,

                section=prepared.section,

                embedding=embedding.tolist(),

                embedding_model=model_id,

                metadata_={
                    **prepared.metadata_,
                    "token_count": prepared.token_count,
                    "tokenizer_model": (
                        prepared.tokenizer_model
                    ),
                },
            )

            for prepared, embedding in zip(
                prepared_chunks,
                embeddings,
            )
        ]

        self.session.add_all(records)

        await self.session.flush()