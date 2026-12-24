import pytest

from evaluation.metrics import (
    recall_at_k,
    reciprocal_rank_at_k,
    ndcg_at_k,
)


def test_recall_at_k():

    relevance = {
        "A": 3,
        "C": 2,
        "F": 1,
    }

    ranked = [
        "B",
        "A",
        "D",
        "C",
        "E",
    ]

    assert recall_at_k(
        ranked,
        relevance,
        5,
    ) == pytest.approx(
        2 / 3
    )


def test_reciprocal_rank():

    assert reciprocal_rank_at_k(
        ["B", "A", "C"],

        {"A": 3, "C": 2},

        3,

    ) == 0.5


def test_perfect_ndcg():

    assert ndcg_at_k(
        ["A", "C", "F"],

        {"A": 3, "C": 2, "F": 1},

        3,

    ) == pytest.approx(1.0)


def test_ndcg_penalizes_poor_ranking():

    relevance = {
        "A": 3,
        "C": 2,
        "F": 1,
    }

    result = ndcg_at_k(
        ["F", "C", "A"],

        relevance,

        3,
    )

    assert 0.0 < result < 1.0


def test_duplicate_does_not_inflate_recall():

    result = recall_at_k(
        ["A", "A", "A"],

        {"A": 3, "B": 2},

        3,
    )

    assert result == 0.5


def test_missing_relevant_results():

    relevance = {"A": 3}

    ranked = ["B", "C"]

    assert recall_at_k(
        ranked, relevance, 2
    ) == 0.0

    assert reciprocal_rank_at_k(
        ranked, relevance, 2
    ) == 0.0

    assert ndcg_at_k(
        ranked, relevance, 2
    ) == 0.0