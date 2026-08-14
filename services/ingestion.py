import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.core.config import settings
from backend.services.document_loader import LoadedDocument, load_document
from backend.services.embeddings import generate_embedding
from backend.services.milvus_store import MilvusStore
from backend.utils.logger import logger


@dataclass
class IngestionResult:
    """Represent the result of document ingestion."""

    filename: str
    chunks_created: int


class DocumentIngestionService:
    """Orchestrate document loading, chunking, embedding, and storage."""

    def __init__(self) -> None:
        """Initialize the document ingestion service."""
        self.vector_store = MilvusStore()

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=[
                "\n\n",  # blank line: heading/section/table boundary
                "\n- ",  # bullet list item boundary
                "\n",
                ". ",
                "? ",
                "! ",
                " ",
                "",
            ],
        )

    def ingest(self, file_path: str | Path) -> IngestionResult:
        """
        Ingest a document into Milvus.

        Args:
            file_path: Path to the document to ingest.

        Returns:
            IngestionResult containing the filename and chunk count.
        """
        path = Path(file_path)

        documents = load_document(path)

        if not documents:
            raise ValueError(
                f"No text could be extracted from document: {path.name}"
            )

        chunks = self._create_chunks(documents)

        if not chunks:
            raise ValueError(
                f"No chunks could be created from document: {path.name}"
            )

        records = self._create_records(chunks)

        self.vector_store.insert(records)

        logger.info(
            "Successfully ingested %s with %d chunks",
            path.name,
            len(records),
        )

        return IngestionResult(
            filename=path.name,
            chunks_created=len(records),
        )

    def _create_chunks(
        self,
        documents: list[LoadedDocument],
    ) -> list[LoadedDocument]:
        """Split loaded documents into smaller chunks."""
        chunks: list[LoadedDocument] = []

        for document in documents:
            text_chunks = self.text_splitter.split_text(
                document.content
            )

            for chunk in text_chunks:
                if not chunk.strip():
                    continue

                chunks.append(
                    LoadedDocument(
                        content=chunk,
                        source_file=document.source_file,
                        page_number=document.page_number,
                    )
                )

        logger.info(
            "Created %d chunks from loaded documents",
            len(chunks),
        )

        return chunks

    def _create_records(
        self,
        chunks: list[LoadedDocument],
    ) -> list[dict[str, Any]]:
        """Generate embeddings and prepare Milvus records."""
        records: list[dict[str, Any]] = []

        for index, chunk in enumerate(chunks):
            embedding = generate_embedding(chunk.content)

            records.append(
                {
                    "id": self._generate_chunk_id(
                        chunk,
                        index,
                    ),
                    "text": chunk.content,
                    "source_file": chunk.source_file,
                    "page_number": (
                        chunk.page_number
                        if chunk.page_number is not None
                        else 0
                    ),
                    "embedding": embedding,
                }
            )

        return records

    @staticmethod
    def _generate_chunk_id(
        chunk: LoadedDocument,
        chunk_index: int,
    ) -> int:
        """
        Generate a deterministic INT64 ID for a document chunk.

        The source file, page number, chunk index, and chunk content
        are included so that different chunks produce different IDs.
        """
        page_number = (
            chunk.page_number
            if chunk.page_number is not None
            else 0
        )

        identifier = (
            f"{chunk.source_file}:"
            f"{page_number}:"
            f"{chunk_index}:"
            f"{chunk.content}"
        )

        digest = hashlib.sha256(
            identifier.encode("utf-8")
        ).hexdigest()

        return int(digest[:15], 16)

ingestion_service = DocumentIngestionService()
