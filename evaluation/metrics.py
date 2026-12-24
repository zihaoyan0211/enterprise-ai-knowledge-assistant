import math


def recall_at_k(
    ranked_ids: list[str],
    relevance: dict[str, int],
    k: int,
) -> float:

    if k < 1:

        raise ValueError(
            "k must be positive"
        )

    relevant = {

        identifier

        for identifier, grade in relevance.items()

        if grade > 0
    }

    if not relevant:

        return 0.0

    retrieved = set(
        ranked_ids[:k]
    )

    return (
        len(retrieved & relevant)
        / len(relevant)
    )


def reciprocal_rank_at_k(
    ranked_ids: list[str],
    relevance: dict[str, int],
    k: int,
) -> float:

    if k < 1:

        raise ValueError(
            "k must be positive"
        )

    for rank, identifier in enumerate(
        ranked_ids[:k],
        start=1,
    ):

        if relevance.get(identifier, 0) > 0:

            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    ranked_ids: list[str],
    relevance: dict[str, int],
    k: int,
) -> float:

    if k < 1:

        raise ValueError(
            "k must be positive"
        )

    if any(
        grade < 0

        for grade in relevance.values()
    ):

        raise ValueError(
            "Relevance grades must be non-negative"
        )

    seen = set()

    dcg = 0.0

    for rank, identifier in enumerate(
        ranked_ids[:k],
        start=1,
    ):

        if identifier in seen:

            continue

        seen.add(identifier)

        grade = relevance.get(
            identifier,
            0,
        )

        dcg += (
            (2 ** grade - 1)
            / math.log2(rank + 1)
        )

    ideal_grades = sorted(
        relevance.values(),
        reverse=True,
    )[:k]

    idcg = sum(

        (2 ** grade - 1)
        / math.log2(rank + 1)

        for rank, grade in enumerate(
            ideal_grades,
            start=1,
        )
    )

    if idcg == 0:

        return 0.0

    return dcg / idcg