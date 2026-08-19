import threading
from typing import Any

from sentence_transformers import CrossEncoder

from backend.core.config import settings
from backend.utils.logger import logger

_model: CrossEncoder | None = None
_model_lock = threading.Lock()


def get_reranker_model() -> CrossEncoder:
    """
    Load and cache the cross-encoder reranking model.

    See embeddings.get_embedding_model()'s docstring for why this uses
    double-checked locking instead of `@lru_cache`, and also runs a
    throwaway `.predict()` call inside the lock before releasing it -
    the same concurrent-first-call race applies here, and construction
    alone wasn't enough to rule it out.
    """
    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                logger.info(
                    "Loading reranker model: %s",
                    settings.reranker_model,
                )
                model = CrossEncoder(settings.reranker_model)
                model.predict([("warmup", "warmup")])
                _model = model

    return _model


def rerank(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    """
    Reorder a pool of embedding-search results by how well each one
    actually answers the query.

    Embedding similarity scores each candidate independently of the
    query's exact wording, so a chunk that merely repeats surface
    vocabulary (a running header, a cover page) can outscore a chunk
    that is genuinely on-topic but phrased differently. A cross-encoder
    scores the (query, candidate) pair directly, which fixes exactly
    that failure mode.

    Args:
        query: The user's question.
        candidates: A wider pool of embedding-search result dicts
            (as returned by MilvusStore.search) to re-score and reorder.
        top_k: How many top-ranked candidates to return.

    Returns:
        Up to `top_k` candidates, reordered by cross-encoder relevance.
        Each returned dict is unmodified - only its position changes.
        The embedding similarity score already on it (used for
        confidence and the UI's match %) is left untouched.
    """
    if not candidates:
        return []

    model = get_reranker_model()
    pairs = [(query, candidate.get("text", "")) for candidate in candidates]
    rerank_scores = model.predict(pairs)

    ranked = sorted(
        zip(rerank_scores, candidates),
        key=lambda scored: scored[0],
        reverse=True,
    )

    return [candidate for _, candidate in ranked[:top_k]]
