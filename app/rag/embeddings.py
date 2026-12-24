import logging

import numpy as np
import torch

from sentence_transformers import SentenceTransformer

from app.core.embedding_config import (
    QUERY_PREFIX,
    embedding_model_id,
    validate_embedding_config,
)


logger = logging.getLogger(__name__)


class InvalidEmbedding(ValueError):
    pass


class InvalidEmbeddingInput(ValueError):
    pass


def normalize_vectors(
    vectors,
    expected_rows: int,
    expected_dim: int,
) -> np.ndarray:

    try:

        matrix = np.asarray(
            vectors,
            dtype=np.float32,
        )

    except (ValueError, TypeError, OverflowError) as exc:

        raise InvalidEmbedding(
            "Unable to convert embeddings to float32"
        ) from exc

    expected_shape = (
        expected_rows,
        expected_dim,
    )

    if matrix.shape != expected_shape:

        raise InvalidEmbedding(
            f"Expected shape {expected_shape}, "
            f"got {matrix.shape}"
        )

    if not np.isfinite(matrix).all():

        raise InvalidEmbedding(
            "Embedding contains NaN or Infinity"
        )

    norms = np.linalg.norm(
        matrix.astype(np.float64),
        axis=1,
        keepdims=True,
    )

    if np.any(norms <= 1e-12):

        raise InvalidEmbedding(
            "Embedding contains a zero vector"
        )

    normalized = (
        matrix / norms
    ).astype(np.float32)

    return normalized


def assert_valid_vectors(
    vectors,
    expected_rows: int,
    expected_dim: int,
) -> np.ndarray:

    try:

        matrix = np.asarray(
            vectors,
            dtype=np.float32,
        )

    except (ValueError, TypeError, OverflowError) as exc:

        raise InvalidEmbedding(
            "Invalid vector representation"
        ) from exc

    if matrix.shape != (
        expected_rows,
        expected_dim,
    ):

        raise InvalidEmbedding(
            "Unexpected embedding shape"
        )

    if not np.isfinite(matrix).all():

        raise InvalidEmbedding(
            "Non-finite vector values"
        )

    norms = np.linalg.norm(
        matrix.astype(np.float64),
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-4,
        rtol=0,
    ):

        raise InvalidEmbedding(
            "Embeddings are not L2 normalized"
        )

    return matrix


def select_device(
    requested: str = "auto",
    allow_cpu_fallback: bool = True,
) -> str:

    if requested == "cpu":

        return "cpu"

    if requested not in {"auto", "mps"}:

        raise ValueError(
            f"Unsupported device: {requested}"
        )

    if torch.backends.mps.is_available():

        return "mps"

    if requested == "auto" or allow_cpu_fallback:

        logger.info(
            "MPS unavailable; using CPU"
        )

        return "cpu"

    raise RuntimeError(
        "MPS requested but unavailable"
    )


class EmbeddingEngine:

    def __init__(
        self,
        settings,
        requested_device: str | None = None,
        allow_cpu_fallback: bool | None = None,
    ):

        validate_embedding_config(settings)

        self.settings = settings

        self.dimension = settings.embedding_dim

        self.model_id = embedding_model_id(
            settings
        )

        self.batch_size = (
            settings.embedding_batch_size
        )

        self.allow_cpu_fallback = (
            settings.embedding_allow_cpu_fallback
            if allow_cpu_fallback is None
            else allow_cpu_fallback
        )

        requested = (
            requested_device
            or settings.embedding_device
        )

        self.device = select_device(
            requested=requested,
            allow_cpu_fallback=(
                self.allow_cpu_fallback
            ),
        )

        # Load once on CPU, then move to the target device.
        self.model = SentenceTransformer(
            settings.embedding_model,
            revision=settings.embedding_revision,
            device="cpu",
            trust_remote_code=False,
        )

        self.model.eval()

        actual_dimension = (
            self.model.get_embedding_dimension()
        )

        if actual_dimension != self.dimension:

            raise InvalidEmbedding(
                f"Model outputs {actual_dimension} dimensions; "
                f"expected {self.dimension}"
            )

        self.max_seq_length = min(
            int(self.model.max_seq_length),
            512,
        )

        self.model.max_seq_length = (
            self.max_seq_length
        )

        self._move_to_device()

        logger.info(
            "Embedding model loaded: model=%s device=%s",
            self.model_id,
            self.device,
        )

    def _move_to_device(self):

        try:

            self.model.to(self.device)

        except (RuntimeError, NotImplementedError):

            if (
                self.device != "mps"
                or not self.allow_cpu_fallback
            ):

                raise

            self._fallback_to_cpu()

    def _fallback_to_cpu(self):

        logger.warning(
            "MPS execution failed; switching model to CPU"
        )

        self.model.to("cpu")

        self.device = "cpu"

    def _validate_inputs(
        self,
        texts: list[str],
    ) -> None:

        if not texts:

            raise InvalidEmbeddingInput(
                "Embedding input cannot be empty"
            )

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):

            raise InvalidEmbeddingInput(
                "Input texts must be non-empty strings"
            )

        encoded = self.model.tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            verbose=False,
        )

        lengths = [
            len(ids)
            for ids in encoded["input_ids"]
        ]

        if any(
            size > self.max_seq_length
            for size in lengths
        ):

            raise InvalidEmbeddingInput(
                "Input exceeds model context length"
            )

    def _run_model(
        self,
        texts: list[str],
        batch_size: int,
    ):

        return self.model.encode(
            texts,
            batch_size=batch_size,
            device=self.device,
            convert_to_numpy=True,
            normalize_embeddings=True,
            precision="float32",
            prompt="",
            show_progress_bar=False,
        )

    def _encode(
        self,
        texts: list[str],
        batch_size: int | None = None,
    ) -> np.ndarray:

        self._validate_inputs(texts)

        actual_batch_size = (
            self.batch_size
            if batch_size is None
            else batch_size
        )

        if actual_batch_size < 1:

            raise ValueError(
                "Batch size must be positive"
            )

        try:

            raw_vectors = self._run_model(
                texts,
                actual_batch_size,
            )

        except (RuntimeError, NotImplementedError):

            if (
                self.device != "mps"
                or not self.allow_cpu_fallback
            ):

                raise

            self._fallback_to_cpu()

            raw_vectors = self._run_model(
                texts,
                actual_batch_size,
            )

        vectors = normalize_vectors(
            raw_vectors,
            expected_rows=len(texts),
            expected_dim=self.dimension,
        )

        return assert_valid_vectors(
            vectors,
            expected_rows=len(texts),
            expected_dim=self.dimension,
        )

    def encode_passages(
        self,
        texts: list[str],
        batch_size: int | None = None,
    ) -> np.ndarray:

        return self._encode(
            texts=texts,
            batch_size=batch_size,
        )

    def encode_query(
        self,
        query: str,
    ) -> np.ndarray:

        if not isinstance(query, str) or not query.strip():

            raise InvalidEmbeddingInput(
                "Query cannot be empty"
            )

        text = (
            QUERY_PREFIX + query.strip()
        )

        vectors = self._encode(
            [text],
            batch_size=1,
        )

        return vectors[0]