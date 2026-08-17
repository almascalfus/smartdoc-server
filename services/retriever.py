from dataclasses import dataclass

from backend.core.config import settings
from backend.services.embeddings import generate_embedding
from backend.services.milvus_store import vector_store
from backend.utils.logger import logger


@dataclass
class RetrievedChunk:
    """Represent a chunk retrieved from the vector store."""

    text: str
    source_file: str
    page_number: int | None
    score: float


class Retriever:
    """Retrieve relevant document chunks for a user query."""

    def __init__(self) -> None:
        """Initialize the retriever."""
        self.vector_store = vector_store
        self.similarity_threshold = settings.similarity_threshold

        logger.info(
            "Retriever initialized with similarity threshold: %.2f",
            self.similarity_threshold,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source_files: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve the most relevant document chunks.

        Results below the configured similarity threshold are
        discarded before being passed to the RAG pipeline.

        Args:
            query: User's natural-language question.
            top_k: Maximum number of chunks to retrieve.
            source_files: If given, restrict retrieval to chunks from
                these source files only. None/empty searches every
                indexed document.

        Returns:
            A list of relevant RetrievedChunk objects.

        Raises:
            ValueError: If the query is empty.
        """
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        logger.info(
            "Retrieving relevant chunks for query: %s (source_files=%s)",
            query,
            source_files,
        )

        query_embedding = generate_embedding(query)

        results = self.vector_store.search(
            embedding=query_embedding,
            limit=top_k,
            source_files=source_files,
        )

        chunks: list[RetrievedChunk] = []

        for result in results:
            chunk = self._convert_result(result)

            logger.info(
                "Retrieved chunk: %s | page=%s | score=%.4f",
                chunk.source_file,
                chunk.page_number,
                chunk.score,
            )

            if chunk.score < self.similarity_threshold:
                logger.info(
                    "Discarding low-relevance chunk: %s | "
                    "score=%.4f < threshold=%.4f",
                    chunk.source_file,
                    chunk.score,
                    self.similarity_threshold,
                )
                continue

            chunks.append(chunk)

        logger.info(
            "Retrieved %d relevant chunks from %d candidates",
            len(chunks),
            len(results),
        )

        return chunks

    @staticmethod
    def _convert_result(
        result: dict,
    ) -> RetrievedChunk:
        """Convert a normalized search result into a RetrievedChunk."""
        page_number = result.get("page_number")

        return RetrievedChunk(
            text=result.get("text", ""),
            source_file=result.get(
                "source_file",
                "unknown",
            ),
            page_number=(
                page_number
                if page_number is not None and page_number > 0
                else None
            ),
            score=float(
                result.get(
                    "distance",
                    0.0,
                )
            ),
        )

retriever = Retriever()
