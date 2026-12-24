from functools import lru_cache

from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


class Settings(BaseSettings):

    app_name: str = "Enterprise AI Knowledge Assistant"
    app_version: str = "0.1.0"
    app_env: str = "development"

    database_url: str
    redis_url: str

    google_api_key: str = ""
    llm_model: str = "gemini-3.5-flash-lite"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_device: str = "auto"
    embedding_revision: str = ""
    embedding_batch_size: int = 32
    embedding_allow_cpu_fallback: bool = True
    embedding_cache_enabled: bool = True
    embedding_cache_ttl_seconds: int = 3600
    embedding_max_attempts: int = 3
    embedding_lease_seconds: int = 900
    embedding_poll_seconds: float = 2.0

    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 30
    jwt_issuer: str = "enterprise-knowledge-assistant"
    jwt_audience: str = "enterprise-knowledge-api"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    upload_dir: str = "data/uploads"

    max_upload_mb: int = 25
    max_pdf_pages: int = 500
    max_document_chars: int = 2_000_000
    max_docx_uncompressed_mb: int = 100

    chunk_size: int = 350
    chunk_overlap: int = 50

    ingestion_max_attempts: int = 3
    ingestion_lease_seconds: int = 900
    ingestion_poll_seconds: float = 2.0

    retrieval_candidate_k: int = 20
    retrieval_rrf_k: int = 60
    retrieval_rerank_k: int = 20
    retrieval_hnsw_ef_search: int = 100
    retrieval_cache_enabled: bool = True
    retrieval_cache_ttl_seconds: int = 120

    reranker_model: str = (
        "cross-encoder/ms-marco-MiniLM-L6-v2"
    )
    reranker_revision: str = ""
    reranker_device: str = "auto"
    reranker_batch_size: int = 16

    llm_timeout_seconds: int = 30
    llm_reasoning_effort: str = "none"

    rag_total_tokens: int = 12000
    rag_max_output_tokens: int = 2048
    rag_margin_tokens: int = 512

    rag_verify_claims: bool = True

    agent_checkpoint_backend: str = "memory"
    agent_max_rounds: int = 2
    agent_max_queries_per_round: int = 3
    agent_timeout_seconds: float = 180.0

    conversation_history_tokens: int = 1200
    conversation_recent_turns: int = 6
    conversation_summary_tokens: int = 400
    conversation_summary_batch: int = 8
    conversation_enable_summary: bool = True



@lru_cache
def get_settings() -> Settings:
    return Settings()