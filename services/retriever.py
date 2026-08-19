from dataclasses import dataclass

from backend.core.config import settings
from backend.services.embeddings import generate_embedding
from backend.services.milvus_store import vector_store
from backend.services.reranker import rerank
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
        self.rerank_candidate_pool = settings.rerank_candidate_pool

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

        A wider pool of embedding-search candidates is fetched first,
        results below the configured similarity threshold are discarded,
        and the survivors are reranked by a cross-encoder before being
        trimmed down to `top_k` - see reranker.py for why embedding
        similarity alone isn't a reliable final ordering.

        Exception: when the search is scoped to specific documents (the
        caller named them) and that scoped pool turns out to be small
        (`settings.small_scope_exhaustive_cutoff`), the threshold filter
        and top_k trimming are both skipped and every chunk those
        documents have is returned instead (still reranked, for a
        sensible citation order). An aggregate question - "How many
        people are in this list?", "Who is the oldest?" - needs to see
        every row a small, explicitly-scoped spreadsheet has. A raw
        embedding similarity score reflects "is this passage generally
        about the same topic as the query," not "is this row part of
        what an aggregate answer needs to cover" - it can and does score
        a genuinely relevant row (a specific person's age, when asked
        who's oldest) below the threshold, which would otherwise answer
        from a silently partial view of the table with no indication
        anything was left out. This can't be done for an unscoped,
        whole-knowledge-base search - there's no small, bounded pool to
        be exhaustive over.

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

        final_k = top_k or settings.top_k

        logger.info(
            "Retrieving relevant chunks for query: %s (source_files=%s)",
            query,
            source_files,
        )

        query_embedding = generate_embedding(query)

        if source_files:
            results = self.vector_store.search(
                embedding=query_embedding,
                limit=settings.scoped_search_limit,
                source_files=source_files,
            )

            if len(results) <= settings.small_scope_exhaustive_cutoff:
                logger.info(
                    "Scoped search pool is small (%d chunks) - returning all "
                    "of it rather than filtering by similarity threshold: %s",
                    len(results),
                    source_files,
                )
                return self._finalize(query, results, top_k=len(results))
        else:
            results = self.vector_store.search(
                embedding=query_embedding,
                limit=max(final_k, self.rerank_candidate_pool),
                source_files=source_files,
            )

        candidates: list[dict] = []

        for result in results:
            distance = float(result.get("distance", 0.0))

            if distance < self.similarity_threshold:
                logger.info(
                    "Discarding low-relevance candidate: %s | "
                    "score=%.4f < threshold=%.4f",
                    result.get("source_file", "unknown"),
                    distance,
                    self.similarity_threshold,
                )
                continue

            candidates.append(result)

        return self._finalize(query, candidates, top_k=final_k, pool_size=len(results))

    def list_indexed_files(self) -> list[str]:
        """Return the distinct filenames currently indexed."""
        return self.vector_store.list_source_files()

    def retrieve_document_overview(
        self,
        source_file: str,
        sample_size: int,
    ) -> list[RetrievedChunk]:
        """
        Retrieve a representative spread of one document's chunks for a
        summarize/overview request, bypassing similarity ranking entirely.

        A "summarize this document" question has no specific fact to
        match an embedding against, so ordinary similarity search -
        which ranks chunks by how well they match the literal wording of
        the question - tends to surface little or nothing above the
        relevance threshold, even though the document plainly has
        content worth summarizing. This instead fetches every chunk the
        document has and, if that's more than `sample_size`, evenly
        samples across it in page order so the context spans the whole
        document rather than just its first few pages.

        Args:
            source_file: Exact filename to summarize.
            sample_size: Maximum number of chunks to return.

        Returns:
            RetrievedChunk objects in page order, or an empty list if
            the file has no indexed chunks.
        """
        records = self.vector_store.get_by_source(source_file)

        if not records:
            return []

        records.sort(key=lambda record: record.get("page_number") or 0)

        if len(records) > sample_size:
            step = len(records) / sample_size
            records = [records[int(index * step)] for index in range(sample_size)]

        chunks = [self._convert_result({**record, "distance": 1.0}) for record in records]

        logger.info(
            "Retrieved a %d-chunk document overview sample for %s",
            len(chunks),
            source_file,
        )

        return chunks

    def _finalize(
        self,
        query: str,
        candidates: list[dict],
        top_k: int,
        pool_size: int | None = None,
    ) -> list[RetrievedChunk]:
        """Rerank surviving candidates, convert them, and log the outcome."""
        reranked = rerank(query, candidates, top_k=top_k)
        chunks = [self._convert_result(result) for result in reranked]

        for chunk in chunks:
            logger.info(
                "Retrieved chunk: %s | page=%s | score=%.4f",
                chunk.source_file,
                chunk.page_number,
                chunk.score,
            )

        logger.info(
            "Retrieved %d relevant chunks from %d candidates%s",
            len(chunks),
            len(candidates),
            f" (pool of {pool_size})" if pool_size is not None else "",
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
