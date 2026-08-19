import threading

from sentence_transformers import SentenceTransformer

from backend.core.config import settings
from backend.utils.logger import logger

_model: SentenceTransformer | None = None
_model_lock = threading.Lock()


def get_embedding_model() -> SentenceTransformer:
    """
    Load and cache the embedding model.

    Deliberately not `@lru_cache` - that only guards the cache dict, not
    the function body, so concurrent first calls (e.g. two /ask requests
    landing before anything has warmed the cache) would each see a
    cache miss and independently construct the model at the same time.
    That's exactly the race that caused a real production hang: two
    concurrent SentenceTransformer(...) constructions collided (visible
    as gRPC fork warnings and a leaked multiprocessing semaphore) and
    the process never recovered, pinning every CPU core indefinitely.
    Double-checked locking here ensures only one thread ever constructs
    the model; everyone else just waits for and reuses it.

    Constructing the model isn't enough on its own, either - its first
    real `.encode()` call does its own one-time lazy setup, which turned
    out to be just as unsafe to run concurrently as construction itself.
    So a throwaway encode() call happens here too, still inside the
    lock, forcing that one-time cost to happen exactly once,
    single-threaded, before anyone is allowed to call this concurrently.
    """
    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                logger.info(
                    "Loading embedding model: %s",
                    settings.embedding_model,
                )
                model = SentenceTransformer(settings.embedding_model)
                model.encode("warmup", convert_to_numpy=True, normalize_embeddings=True)
                _model = model

    return _model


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
