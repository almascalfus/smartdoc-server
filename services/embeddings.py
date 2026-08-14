from functools import lru_cache

from sentence_transformers import SentenceTransformer

from backend.core.config import settings
from backend.utils.logger import logger


@lru_cache
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the embedding model."""
    logger.info(
        "Loading embedding model: %s",
        settings.embedding_model,
    )
    return SentenceTransformer(settings.embedding_model)


def generate_embedding(text: str) -> list[float]:
    """
    Generate an embedding vector for the given text.

    Args:
        text: Text to convert into an embedding.

    Returns:
        A 384-dimensional embedding vector.

    Raises:
        ValueError: If the input text is empty.
    """
    if not text.strip():
        raise ValueError("Cannot generate an embedding for empty text.")

    model = get_embedding_model()

    embedding = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)

    return embedding.tolist()
