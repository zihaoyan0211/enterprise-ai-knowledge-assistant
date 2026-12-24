import uuid

from unittest.mock import Mock

import numpy as np
import pytest

from app.schemas.search import SearchHit

from app.rag.reranker import (
    CrossEncoderReranker,
)


def make_candidate(position):

    return SearchHit(
        chunk_id=uuid.UUID(int=position),

        document_id=uuid.UUID(int=100),

        chunk_index=position,

        content=f"Passage {position}",

        filename="test.pdf",

        page_number=1,

        section=None,
    )


@pytest.fixture
def reranker():

    # Avoid loading model weights in unit tests.
    instance = (
        CrossEncoderReranker.__new__(
            CrossEncoderReranker
        )
    )

    instance.device = "cpu"

    instance.allow_cpu_fallback = True

    instance.batch_size = 16

    instance.model = Mock()

    return instance


def test_reranking_order(
    reranker,
    monkeypatch,
):

    monkeypatch.setattr(
        reranker,

        "_predict",

        lambda pairs: np.array([
            1.0,
            8.0,
            -2.0,
        ]),
    )

    candidates = [
        make_candidate(1),
        make_candidate(2),
        make_candidate(3),
    ]

    ranked = reranker.rerank(
        "test query",

        candidates,

        top_k=2,
    )

    assert len(ranked) == 2

    assert ranked[0].chunk_id == (
        uuid.UUID(int=2)
    )

    assert ranked[0].rerank_score == 8.0

    assert ranked[1].chunk_id == (
        uuid.UUID(int=1)
    )


def test_invalid_reranker_score(
    reranker,
    monkeypatch,
):

    monkeypatch.setattr(
        reranker,

        "_predict",

        lambda pairs: np.array([
            float("nan"),
        ]),
    )

    with pytest.raises(RuntimeError):

        reranker.rerank(
            "query",

            [make_candidate(1)],

            top_k=1,
        )


def test_reranker_empty_candidates(
    reranker,
):

    assert reranker.rerank(
        "query",

        [],

        top_k=5,
    ) == []


def test_reranker_mps_fallback(
    reranker,
    monkeypatch,
):

    reranker.device = "mps"

    devices = []

    def predict(pairs):

        devices.append(
            reranker.device
        )

        if reranker.device == "mps":

            raise RuntimeError(
                "Simulated MPS error"
            )

        return np.array([2.5])

    monkeypatch.setattr(
        reranker,
        "_predict",
        predict,
    )

    results = reranker.rerank(
        "query",

        [make_candidate(1)],

        top_k=1,
    )

    assert reranker.device == "cpu"

    assert devices == [
        "mps",
        "cpu",
    ]

    assert results[0].rerank_score == 2.5