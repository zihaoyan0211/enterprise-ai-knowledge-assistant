import time
import uuid

from app.schemas.search import (
    RankedRef,
    SearchRequest,
    SearchResponse,
    SearchHit,
)

from app.repositories.retrieval import (
    RetrievalRepository,
)

from app.rag.fusion import (
    reciprocal_rank_fusion,
)

from app.services.retrieval_cache import (
    build_retrieval_cache_key,
)


class RetrievalService:

    def __init__(
        self,
        session,
        models,
        cache,
        settings,
    ):

        self.session = session

        self.models = models

        self.cache = cache

        self.settings = settings

    async def _hydrate(
        self,
        repository,
        refs: list[RankedRef],
    ) -> list[SearchHit]:

        records = await repository.hydrate(
            [
                ref.chunk_id
                for ref in refs
            ]
        )

        hits = []

        for ref in refs:

            record = records.get(
                ref.chunk_id
            )

            if record is None:
                continue

            hit = record.model_copy(
                update={
                    **ref.model_dump(
                        exclude={"chunk_id"}
                    ),
                    "rank": len(hits) + 1,
                }
            )

            hits.append(hit)

        return hits

    def _response(
        self,
        request: SearchRequest,
        hits: list[SearchHit],
        cache_hit: bool,
        start: float,
    ) -> SearchResponse:

        return SearchResponse(
            query=request.query,

            mode=request.mode,

            model_id=self.models.model_id,

            results=hits,

            cache_hit=cache_hit,

            latency_ms=round(
                (
                    time.perf_counter() - start
                ) * 1000,
                2,
            ),
        )

    async def search(
            self,
            owner_id: uuid.UUID,
            request: SearchRequest,
    ) -> SearchResponse:

        start = time.perf_counter()

        model_id = self.models.model_id

        reranker_id = (

            self.models.reranker_id

            if request.mode == "hybrid_rerank"

            else None
        )

        candidate_k = max(
            request.top_k,

            self.settings.retrieval_candidate_k,

            (
                self.settings.retrieval_rerank_k
                if request.mode == "hybrid_rerank"
                else 0
            ),
        )

        rerank_k = max(
            request.top_k,

            self.settings.retrieval_rerank_k,
        )

        if (
                not 1 <= candidate_k <= 100
                or not 1 <= rerank_k <= 100
                or self.settings.retrieval_rrf_k < 1
        ):
            raise RuntimeError(
                "Invalid retrieval configuration"
            )

        repository = RetrievalRepository(
            session=self.session,

            owner_id=owner_id,

            model_id=model_id,

            filters=request.filters,
        )

        caching = (
                request.use_cache
                and self.cache.enabled
        )

        cache_key = None

        initial_signature = None

        if caching:
            initial_signature = (
                await repository.corpus_signature()
            )

        # Release read-only transaction before
        # network calls or model inference.
        await self.session.rollback()

        if caching:

            cache_key = build_retrieval_cache_key(
                owner_id=owner_id,

                request=request,

                corpus_signature=initial_signature,

                model_id=model_id,

                reranker_id=reranker_id,

                parameters={
                    "candidate_k": candidate_k,

                    "rerank_k": rerank_k,

                    "rrf_k": (
                        self.settings.retrieval_rrf_k
                    ),

                    "ef_search": (
                        self.settings.retrieval_hnsw_ef_search
                    ),
                },
            )

            cached = await self.cache.get(
                cache_key,

                top_k=request.top_k,
            )

            if cached is not None:

                hits = await self._hydrate(
                    repository,

                    cached,
                )

                await self.session.rollback()

                if len(hits) == len(cached):
                    return self._response(
                        request,

                        hits,

                        cache_hit=True,

                        start=start,
                    )

        semantic_hits = []

        keyword_hits = []

        if request.mode in {
            "semantic",
            "hybrid",
            "hybrid_rerank",
        }:
            query_vector = (
                await self.models.embed_query(
                    request.query
                )
            )

            semantic_hits = (
                await repository.semantic_search(
                    query_vector=query_vector,

                    limit=candidate_k,

                    vector_mode=request.vector_mode,

                    ef_search=(
                        self.settings.retrieval_hnsw_ef_search
                    ),
                )
            )

        if request.mode in {
            "keyword",
            "hybrid",
            "hybrid_rerank",
        }:
            keyword_hits = (
                await repository.keyword_search(
                    query=(
                            request.keyword_query
                            or request.query
                    ),

                    limit=candidate_k,
                )
            )

        # All repository outputs are Pydantic DTOs.
        # They remain usable after the session rollback.
        await self.session.rollback()

        if request.mode == "semantic":

            ranked = semantic_hits

        elif request.mode == "keyword":

            ranked = keyword_hits

        else:

            ranked = reciprocal_rank_fusion(
                semantic_hits,

                keyword_hits,

                k=self.settings.retrieval_rrf_k,
            )

            if request.mode == "hybrid_rerank":
                ranked = await self.models.rerank(
                    request.query,

                    ranked[:rerank_k],

                    request.top_k,
                )

        selected = ranked[:request.top_k]

        refs = [

            RankedRef.model_validate(
                hit.model_dump()
            )

            for hit in selected
        ]

        # Recheck ownership and ready status after reranking.
        hits = await self._hydrate(
            repository,
            refs,
        )

        final_signature = None

        if caching:
            final_signature = (
                await repository.corpus_signature()
            )

        await self.session.rollback()

        if (
                caching

                and cache_key is not None

                and initial_signature == final_signature

                and len(hits) == len(refs)
        ):
            await self.cache.set(
                cache_key,

                [
                    RankedRef.model_validate(
                        hit.model_dump()
                    )

                    for hit in hits
                ],
            )

        return self._response(
            request,

            hits,

            cache_hit=False,

            start=start,
        )