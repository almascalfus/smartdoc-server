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

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Retrieval
    top_k: int = 5
    # Cosine similarity floor for keeping a retrieved chunk. Small bi-encoder
    # models (e.g. all-MiniLM-L6-v2) routinely score genuinely relevant
    # question/answer pairs in the 0.25-0.45 range, so 0.60 discarded most
    # correct matches. Tune per corpus/embedding model if needed.
    similarity_threshold: float = 0.25

    # API
    app_name: str = "SmartDoc API"
    app_version: str = "1.0.0"

@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()

settings = get_settings()
