import logging
import re

import numpy as np
import torch

from sentence_transformers import CrossEncoder

from app.rag.embeddings import select_device
from app.schemas.search import SearchHit


logger = logging.getLogger(__name__)


def reranker_model_id(settings) -> str:

    if not re.fullmatch(
        r"[0-9a-f]{40}",
        settings.reranker_revision,
    ):

        raise ValueError(
            "Set RERANKER_REVISION to a model commit SHA"
        )

    return (
        f"{settings.reranker_model}"
        f"@{settings.reranker_revision}"
        ":logit-512-v1"
    )


class CrossEncoderReranker:

    def __init__(
        self,
        settings,
    ):

        self.model_id = reranker_model_id(
            settings
        )

        self.batch_size = (
            settings.reranker_batch_size
        )

        self.allow_cpu_fallback = (
            settings.embedding_allow_cpu_fallback
        )

        self.device = select_device(
            requested=settings.reranker_device,

            allow_cpu_fallback=(
                self.allow_cpu_fallback
            ),
        )

        self.model = CrossEncoder(
            settings.reranker_model,

            revision=settings.reranker_revision,

            device="cpu",

            max_length=512,

            trust_remote_code=False,
        )

        try:

            self.model.to(self.device)

        except (
            RuntimeError,
            NotImplementedError,
        ):

            if (
                self.device != "mps"
                or not self.allow_cpu_fallback
            ):

                raise

            self.fallback_to_cpu()

        logger.info(
            "Reranker loaded: model=%s device=%s",
            self.model_id,
            self.device,
        )

    def fallback_to_cpu(self):

        self.model.to("cpu")

        self.device = "cpu"

        logger.warning(
            "Reranker switched to CPU"
        )

    def _predict(self, pairs):

        return self.model.predict(
            pairs,

            batch_size=self.batch_size,

            activation_fn=torch.nn.Identity(),

            convert_to_numpy=True,

            show_progress_bar=False,
        )

    def rerank(
        self,
        query: str,
        candidates: list[SearchHit],
        top_k: int,
    ) -> list[SearchHit]:

        if top_k < 1:

            raise ValueError(
                "top_k must be positive"
            )

        if not candidates:

            return []

        pairs = [

            (query, hit.content)

            for hit in candidates
        ]

        try:

            raw_scores = self._predict(
                pairs
            )

        except (
            RuntimeError,
            NotImplementedError,
        ):

            if (
                self.device != "mps"
                or not self.allow_cpu_fallback
            ):

                raise

            self.fallback_to_cpu()

            raw_scores = self._predict(
                pairs
            )

        scores = np.asarray(
            raw_scores,
            dtype=np.float32,
        )

        if scores.shape == (
            len(candidates),
            1,
        ):

            scores = scores[:, 0]

        if scores.shape != (
            len(candidates),
        ):

            raise RuntimeError(
                "Unexpected reranker output shape"
            )

        if not np.isfinite(scores).all():

            raise RuntimeError(
                "Non-finite reranker scores"
            )

        ranked = [

            hit.model_copy(
                update={
                    "rerank_score": float(score)
                }
            )

            for hit, score in zip(
                candidates,
                scores,
            )
        ]

        # Preserve input order for equal scores.
        ranked.sort(
            key=lambda hit: -hit.rerank_score
        )

        return ranked[:top_k]