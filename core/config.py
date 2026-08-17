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

    confidence_high_threshold: float = 0.55
    confidence_medium_threshold: float = 0.35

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
