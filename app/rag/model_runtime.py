import threading

from starlette.concurrency import (
    run_in_threadpool,
)

from app.core.embedding_config import (
    embedding_model_id,
)

from app.rag.embeddings import (
    EmbeddingEngine,
)

from app.rag.reranker import (
    CrossEncoderReranker,
    reranker_model_id,
)


class RetrievalModels:

    def __init__(
        self,
        settings,
    ):

        self.settings = settings

        self._encoder = None

        self._reranker = None

        self._lock = threading.RLock()

    @property
    def model_id(self):

        return embedding_model_id(
            self.settings
        )

    @property
    def reranker_id(self):

        return reranker_model_id(
            self.settings
        )

    def _embed_query_sync(
        self,
        query: str,
    ):

        with self._lock:

            if self._encoder is None:

                self._encoder = EmbeddingEngine(
                    self.settings
                )

            return self._encoder.encode_query(
                query
            )

    async def embed_query(
        self,
        query: str,
    ):

        return await run_in_threadpool(
            self._embed_query_sync,
            query,
        )

    def _rerank_sync(
        self,
        query,
        candidates,
        top_k,
    ):

        with self._lock:

            if self._reranker is None:

                self._reranker = (
                    CrossEncoderReranker(
                        self.settings
                    )
                )

            return self._reranker.rerank(
                query,
                candidates,
                top_k,
            )

    async def rerank(
        self,
        query,
        candidates,
        top_k,
    ):

        if not candidates:

            return []

        return await run_in_threadpool(
            self._rerank_sync,
            query,
            candidates,
            top_k,
        )