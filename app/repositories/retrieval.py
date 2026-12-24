import hashlib
import json
import uuid

import numpy as np

from sqlalchemy import (
    select,
    func,
    literal_column,
    text,
)

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chunk import Chunk
from app.models.document import Document

from app.schemas.search import (
    SearchFilters,
    SearchHit,
)

from app.rag.embeddings import (
    assert_valid_vectors,
)


class RetrievalRepository:

    def __init__(
        self,
        session: AsyncSession,
        owner_id: uuid.UUID,
        model_id: str,
        filters: SearchFilters,
    ):

        self.session = session

        self.owner_id = owner_id

        self.model_id = model_id

        self.filters = filters

    def document_conditions(self):

        conditions = [
            Document.owner_id == self.owner_id,

            Document.status == "ready",

            Document.indexed_model == self.model_id,
        ]

        if self.filters.document_ids is not None:

            conditions.append(
                Document.id.in_(
                    self.filters.document_ids
                )
            )

        if self.filters.file_type is not None:

            conditions.append(
                Document.file_type
                == self.filters.file_type
            )

        return conditions

    def chunk_conditions(self):

        conditions = [
            Chunk.embedding_model
            == self.model_id,
        ]

        if self.filters.page_number is not None:

            conditions.append(
                Chunk.page_number
                == self.filters.page_number
            )

        if self.filters.section is not None:

            conditions.append(
                Chunk.section
                == self.filters.section
            )

        return conditions

    def base_statement(self):

        return (
            select(
                Chunk.id.label("chunk_id"),

                Chunk.document_id,

                Chunk.chunk_index,

                Chunk.content,

                Chunk.page_number,

                Chunk.section,

                Document.filename,
            )

            .select_from(Chunk)

            .join(
                Document,
                Chunk.document_id == Document.id,
            )

            .where(
                *self.document_conditions(),
                *self.chunk_conditions(),
            )
        )

    async def corpus_signature(self) -> str:

        statement = (
            select(
                Document.id,
                Document.indexed_at,
                Document.indexed_model,
                Document.chunk_count,
            )

            .where(
                *self.document_conditions()
            )

            .order_by(Document.id)
        )

        result = await self.session.execute(
            statement
        )

        records = [

            [
                str(row.id),

                (
                    row.indexed_at.isoformat()
                    if row.indexed_at
                    else None
                ),

                row.indexed_model,

                row.chunk_count,
            ]

            for row in result
        ]

        payload = json.dumps(
            records,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()

    async def semantic_search(
            self,
            query_vector,
            limit: int,
            vector_mode: str = "exact",
            ef_search: int = 100,
    ) -> list[SearchHit]:

        vectors = assert_valid_vectors(
            np.asarray(query_vector).reshape(1, -1),
            expected_rows=1,
            expected_dim=384,
        )

        distance = (
            Chunk.embedding.cosine_distance(
                vectors[0].tolist()
            )
        )

        base = self.base_statement().add_columns(
            distance.label("distance")
        )

        async def execute_exact():

            # Materialize the complete authorized result
            # before ordering. This prevents an ANN scan
            # from silently replacing the exact baseline.
            candidates = (
                base.cte("authorized_candidates")
                .prefix_with(
                    "MATERIALIZED",
                    dialect="postgresql",
                )
            )

            statement = (
                select(candidates)

                .order_by(
                    candidates.c.distance,
                    candidates.c.chunk_id,
                )

                .limit(limit)
            )

            result = await self.session.execute(
                statement
            )

            return list(result.mappings())

        if vector_mode == "exact":

            rows = await execute_exact()

        elif vector_mode == "hnsw":

            search_depth = min(
                1000,
                max(ef_search, limit),
            )

            await self.session.execute(
                text(
                    "SELECT set_config("
                    "'hnsw.ef_search', "
                    ":value, true)"
                ),
                {
                    "value": str(search_depth)
                },
            )

            version = await self.session.scalar(
                text(
                    "SELECT extversion "
                    "FROM pg_extension "
                    "WHERE extname = 'vector'"
                )
            )

            if version:

                import re

                match = re.match(
                    r"(\d+)\.(\d+)",
                    version,
                )

                if match and (
                        int(match[1]),
                        int(match[2]),
                ) >= (0, 8):
                    await self.session.execute(
                        text(
                            "SELECT set_config("
                            "'hnsw.iterative_scan', "
                            "'strict_order', true)"
                        )
                    )

            statement = (
                base.order_by(distance)
                .limit(limit)
            )

            result = await self.session.execute(
                statement
            )

            rows = list(result.mappings())

            if len(rows) < limit:
                # Filtered ANN queries may return too few
                # results. Use exact search as fallback.
                rows = await execute_exact()

        else:

            raise ValueError(
                "Unsupported vector search mode"
            )

        hits = []

        for row in rows:
            data = dict(row)

            value = float(
                data.pop("distance")
            )

            hits.append(
                SearchHit(
                    **data,
                    semantic_score=1.0 - value,
                )
            )

        return hits

    async def keyword_search(
        self,
        query: str,
        limit: int,
    ) -> list[SearchHit]:

        language = literal_column(
            "'english'::regconfig"
        )

        tsquery = func.websearch_to_tsquery(
            language,
            query,
        )

        score = func.ts_rank_cd(
            Chunk.search_vector,
            tsquery,
        )

        statement = (

            self.base_statement()

            .add_columns(
                score.label("keyword_score")
            )

            .where(
                Chunk.search_vector.bool_op(
                    "@@"
                )(tsquery)
            )

            .order_by(
                score.desc(),
                Chunk.id,
            )

            .limit(limit)
        )

        result = await self.session.execute(
            statement
        )

        return [

            SearchHit(
                **dict(row)
            )

            for row in result.mappings()
        ]

    async def hydrate(
        self,
        chunk_ids: list[uuid.UUID],
    ) -> dict[uuid.UUID, SearchHit]:

        if not chunk_ids:
            return {}

        statement = (
            self.base_statement()

            .where(
                Chunk.id.in_(chunk_ids)
            )
        )

        result = await self.session.execute(
            statement
        )

        hits = [

            SearchHit(
                **dict(row)
            )

            for row in result.mappings()
        ]

        return {
            hit.chunk_id: hit
            for hit in hits
        }