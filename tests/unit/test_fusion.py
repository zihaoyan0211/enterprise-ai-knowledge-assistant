import uuid

import pytest

from app.schemas.search import SearchHit

from app.rag.fusion import reciprocal_rank_fusion


def make_hit(
    identifier,
    semantic=None,
    keyword=None,
):

    return SearchHit(
        chunk_id=uuid.UUID(int=identifier),

        document_id=uuid.UUID(int=100),

        chunk_index=identifier,

        filename="test.pdf",

        content=f"Chunk {identifier}",

        page_number=1,

        section=None,

        semantic_score=semantic,

        keyword_score=keyword,
    )


def test_rrf_merges_rankings():

    semantic = [
        make_hit(1, semantic=0.9),
        make_hit(2, semantic=0.8),
    ]

    keyword = [
        make_hit(2, keyword=0.5),
        make_hit(3, keyword=0.3),
    ]

    result = reciprocal_rank_fusion(
        semantic,

        keyword,

        k=60,
    )

    assert result[0].chunk_id == (
        uuid.UUID(int=2)
    )

    assert len(result) == 3

    assert result[0].rrf_score == (
        pytest.approx(
            1 / 62 + 1 / 61
        )
    )

    assert result[0].semantic_score == 0.8

    assert result[0].keyword_score == 0.5


def test_rrf_empty_results():

    assert reciprocal_rank_fusion(
        [],
        [],
    ) == []


def test_rrf_one_retriever():

    semantic = [
        make_hit(1),
        make_hit(2),
    ]

    result = reciprocal_rank_fusion(
        semantic,
        [],
    )

    assert [
        hit.chunk_id
        for hit in result
    ] == [
        uuid.UUID(int=1),
        uuid.UUID(int=2),
    ]


def test_rrf_ignores_duplicate_ids():

    hit = make_hit(1)

    result = reciprocal_rank_fusion(
        [hit, hit],
        [],
    )

    assert len(result) == 1

    assert result[0].rrf_score == (
        pytest.approx(1 / 61)
    )


def test_invalid_rrf_constant():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            [],
            [],
            k=0,
        )