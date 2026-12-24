import numpy as np
import pytest

from app.core.config import get_settings
from app.core.embedding_config import QUERY_PREFIX

from app.rag import embeddings as module

from app.rag.embeddings import (
    EmbeddingEngine,
    InvalidEmbedding,
    InvalidEmbeddingInput,
    normalize_vectors,
    assert_valid_vectors,
    select_device,
)


def test_normalize_vectors():

    vectors = normalize_vectors(
        [[3.0, 4.0]],
        expected_rows=1,
        expected_dim=2,
    )

    np.testing.assert_allclose(
        vectors,
        [[0.6, 0.8]],
        atol=1e-6,
    )

    assert vectors.dtype == np.float32


@pytest.mark.parametrize(
    "vectors",
    [
        [[0.0, 0.0]],
        [[float("nan"), 1.0]],
        [[float("inf"), 1.0]],
        [[1.0, 2.0, 3.0]],
    ],
)
def test_invalid_vectors_rejected(vectors):

    with pytest.raises(InvalidEmbedding):

        normalize_vectors(
            vectors,
            expected_rows=1,
            expected_dim=2,
        )


def test_reject_unnormalized_vector():

    with pytest.raises(InvalidEmbedding):

        assert_valid_vectors(
            [[3.0, 4.0]],
            expected_rows=1,
            expected_dim=2,
        )


def test_cpu_device_selection():

    assert select_device("cpu") == "cpu"


def test_auto_device_selection(monkeypatch):

    monkeypatch.setattr(
        module.torch.backends.mps,
        "is_available",
        lambda: False,
    )

    assert select_device("auto") == "cpu"


def test_mps_without_fallback(monkeypatch):

    monkeypatch.setattr(
        module.torch.backends.mps,
        "is_available",
        lambda: False,
    )

    with pytest.raises(RuntimeError):

        select_device(
            "mps",
            allow_cpu_fallback=False,
        )


class FakeSentenceTransformer:

    def __init__(
        self,
        *args,
        **kwargs,
    ):

        self.max_seq_length = 512

        self.device = "cpu"

        self.last_texts = []

        self.encode_devices = []

        self.fail_mps = False

    def eval(self):

        return self

    def to(self, device):

        self.device = device

        return self

    def get_embedding_dimension(self):

        return 384

    def tokenizer(
        self,
        texts,
        **kwargs,
    ):

        return {
            "input_ids": [

                list(
                    range(len(text.split()) + 2)
                )

                for text in texts
            ]
        }

    def encode(
        self,
        texts,
        device,
        **kwargs,
    ):

        self.last_texts = texts

        self.encode_devices.append(
            device
        )

        if (
            device == "mps"
            and self.fail_mps
        ):

            raise RuntimeError(
                "Simulated MPS failure"
            )

        return np.ones(
            (len(texts), 384),
            dtype=np.float32,
        )


@pytest.fixture
def fake_engine_settings():

    return get_settings().model_copy(
        update={
            "embedding_model": (
                "BAAI/bge-small-en-v1.5"
            ),
            "embedding_revision": "a" * 40,
            "embedding_dim": 384,
            "embedding_device": "cpu",
        }
    )


@pytest.fixture
def fake_engine(
    monkeypatch,
    fake_engine_settings,
):

    monkeypatch.setattr(
        module,
        "SentenceTransformer",
        FakeSentenceTransformer,
    )

    return EmbeddingEngine(
        fake_engine_settings
    )


def test_batch_embedding_shape(fake_engine):

    vectors = fake_engine.encode_passages(
        ["First passage", "Second passage"]
    )

    assert vectors.shape == (2, 384)

    np.testing.assert_allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-4,
    )


def test_query_prefix(fake_engine):

    vector = fake_engine.encode_query(
        "What is our vacation policy?"
    )

    assert vector.shape == (384,)

    assert fake_engine.model.last_texts == [
        QUERY_PREFIX
        + "What is our vacation policy?"
    ]


def test_passage_has_no_query_prefix(fake_engine):

    fake_engine.encode_passages(
        ["Company policy"]
    )

    assert fake_engine.model.last_texts == [
        "Company policy"
    ]


def test_overlong_input_rejected(fake_engine):

    text = "word " * 600

    with pytest.raises(InvalidEmbeddingInput):

        fake_engine.encode_passages(
            [text]
        )


def test_mps_runtime_fallback(
    monkeypatch,
    fake_engine_settings,
):

    monkeypatch.setattr(
        module,
        "SentenceTransformer",
        FakeSentenceTransformer,
    )

    monkeypatch.setattr(
        module.torch.backends.mps,
        "is_available",
        lambda: True,
    )

    encoder = EmbeddingEngine(
        fake_engine_settings,
        requested_device="mps",
        allow_cpu_fallback=True,
    )

    encoder.model.fail_mps = True

    vectors = encoder.encode_passages(
        ["Test passage"]
    )

    assert encoder.device == "cpu"

    assert encoder.model.encode_devices == [
        "mps",
        "cpu",
    ]

    assert vectors.shape == (1, 384)