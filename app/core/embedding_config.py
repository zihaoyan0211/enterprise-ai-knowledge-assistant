import re


QUERY_PREFIX = (
    "Represent this sentence for searching "
    "relevant passages: "
)

VECTOR_PROFILE = "l2-f32-v1"


def validate_embedding_config(settings) -> None:

    if settings.embedding_model != (
        "BAAI/bge-small-en-v1.5"
    ):

        raise ValueError(
            "This schema currently supports BGE-small-en-v1.5"
        )

    if settings.embedding_dim != 384:

        raise ValueError(
            "Embedding dimension must match VECTOR(384)"
        )

    if not re.fullmatch(
        r"[0-9a-f]{40}",
        settings.embedding_revision,
    ):

        raise ValueError(
            "Set EMBEDDING_REVISION to a model commit SHA"
        )

    if settings.embedding_device not in {
        "auto",
        "cpu",
        "mps",
    }:

        raise ValueError(
            "Unsupported embedding device"
        )

    if settings.embedding_batch_size < 1:

        raise ValueError(
            "Invalid embedding batch size"
        )

    if (
        settings.embedding_max_attempts < 1
        or settings.embedding_lease_seconds <= 0
        or settings.embedding_poll_seconds <= 0
        or settings.embedding_cache_ttl_seconds <= 0
    ):

        raise ValueError(
            "Invalid embedding worker configuration"
        )


def tokenizer_model_id(settings) -> str:

    validate_embedding_config(settings)

    return (
        f"{settings.embedding_model}"
        f"@{settings.embedding_revision}"
    )


def embedding_model_id(settings) -> str:

    return (
        f"{tokenizer_model_id(settings)}"
        f":{VECTOR_PROFILE}"
    )


def document_cache_key(
    owner_id,
    document_id,
) -> str:

    return (
        f"embedding:v1:{owner_id}:{document_id}"
    )