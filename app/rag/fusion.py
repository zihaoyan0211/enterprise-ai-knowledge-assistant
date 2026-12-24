from app.schemas.search import SearchHit


def reciprocal_rank_fusion(
    semantic_hits: list[SearchHit],
    keyword_hits: list[SearchHit],
    k: int = 60,
) -> list[SearchHit]:

    if k < 1:

        raise ValueError(
            "RRF constant must be positive"
        )

    by_id = {}

    scores = {}

    for ranked_hits in (
        semantic_hits,
        keyword_hits,
    ):

        seen = set()

        for rank, hit in enumerate(
            ranked_hits,
            start=1,
        ):

            chunk_id = hit.chunk_id

            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            if chunk_id not in by_id:

                by_id[chunk_id] = hit.model_copy()

                scores[chunk_id] = 0.0

            else:

                existing = by_id[chunk_id]

                updates = {}

                if hit.semantic_score is not None:

                    updates["semantic_score"] = (
                        hit.semantic_score
                    )

                if hit.keyword_score is not None:

                    updates["keyword_score"] = (
                        hit.keyword_score
                    )

                by_id[chunk_id] = (
                    existing.model_copy(
                        update=updates
                    )
                )

            scores[chunk_id] += (
                1.0 / (k + rank)
            )

    results = [

        hit.model_copy(
            update={
                "rrf_score": scores[chunk_id]
            }
        )

        for chunk_id, hit in by_id.items()
    ]

    results.sort(
        key=lambda hit: (
            -hit.rrf_score,
            str(hit.chunk_id),
        )
    )

    return results