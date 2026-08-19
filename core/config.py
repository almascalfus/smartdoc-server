from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI
    openai_api_key: str
    llm_model: str = "gpt-4.1-mini"

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # Milvus
    milvus_db_path: str = "./backend/milvus.db"
    milvus_collection_name: str = "internal_docs"
    milvus_dimension: int = 384

    database_url: str = "postgresql+psycopg://smartdoc:smartdoc@localhost:5432/smartdoc"

    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Retrieval
    top_k: int = 5

    similarity_threshold: float = 0.25

    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidate_pool: int = 30

    # When a search is scoped to specific documents (the caller named
    # them), search this wide up front to see the whole scoped pool -
    # and if that pool has at most `small_scope_exhaustive_cutoff`
    # chunks, skip the similarity threshold and top_k trimming entirely
    # and return all of it. See Retriever.retrieve()'s docstring for why:
    # an aggregate question over a small, explicitly-scoped spreadsheet
    # needs every row, not just whichever ones score above a semantic
    # similarity threshold tuned for "is this generally on-topic," not
    # "is this part of what an aggregate answer needs to cover."
    scoped_search_limit: int = 200
    small_scope_exhaustive_cutoff: int = 40

    # When a question asks to summarize/give an overview of one named
    # document, retrieval bypasses similarity ranking (see
    # Retriever.retrieve_document_overview()) and instead samples this
    # many chunks spread evenly across the whole document.
    overview_sample_size: int = 30

    confidence_high_threshold: float = 0.55
    confidence_medium_threshold: float = 0.35

    # How far below the best-scoring retrieved chunk another chunk is
    # still allowed to fall and still be shown as a citation (see
    # RAGChain._filter_for_citation()). Chosen to be strict: a handful
    # of near-tied top matches all get cited together, but a chunk that
    # only cleared the (much more permissive) absolute similarity_
    # threshold because an exhaustive scoped search included it - not
    # because it specifically backed this answer - gets left out.
    citation_relative_margin: float = 0.15

    max_followup_questions: int = 3
    max_starter_questions: int = 3

    max_files_per_upload: int = 10
    max_file_size_mb: int = 20
    max_total_upload_size_mb: int = 100

    # API
    app_name: str = "SmartDoc API"
    app_version: str = "1.0.0"

    cors_allowed_origins: str = "http://localhost:5173"

    @property
    def cors_allowed_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_allowed_origins.split(",") if origin.strip()]

@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()

settings = get_settings()
