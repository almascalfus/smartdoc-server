from typing import Any

from pymilvus import DataType, MilvusClient

from backend.core.config import settings
from backend.utils.logger import logger


def _escape_filter_value(value: str) -> str:
    """Escape a string for embedding in a Milvus boolean filter expression."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


class MilvusStore:
    """Manage vector storage and similarity search in Milvus."""

    def __init__(self) -> None:
        """Initialize the Milvus client and collection."""
        self.client = MilvusClient(settings.milvus_db_path)
        self.collection_name = settings.milvus_collection_name
        self.dimension = settings.embedding_dimension

        self._create_collection()
        self._load_collection()

    def _create_collection(self) -> None:
        """Create the Milvus collection if it does not exist."""
        if self.client.has_collection(self.collection_name):
            logger.info(
                "Milvus collection already exists: %s",
                self.collection_name,
            )
            return

        schema = self.client.create_schema(
            auto_id=False,
            enable_dynamic_field=False,
        )

        schema.add_field(
            field_name="id",
            datatype=DataType.INT64,
            is_primary=True,
        )

        schema.add_field(
            field_name="text",
            datatype=DataType.VARCHAR,
            max_length=65535,
        )

        schema.add_field(
            field_name="source_file",
            datatype=DataType.VARCHAR,
            max_length=512,
        )

        schema.add_field(
            field_name="page_number",
            datatype=DataType.INT64,
        )

        schema.add_field(
            field_name="embedding",
            datatype=DataType.FLOAT_VECTOR,
            dim=self.dimension,
        )

        index_params = self.client.prepare_index_params()

        index_params.add_index(
            field_name="embedding",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )

        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )

        logger.info(
            "Created Milvus collection: %s",
            self.collection_name,
        )

    def _load_collection(self) -> None:
        """Load the collection into memory for searching."""
        self.client.load_collection(
            collection_name=self.collection_name,
        )

        logger.info(
            "Loaded Milvus collection: %s",
            self.collection_name,
        )

    def insert(
        self,
        records: list[dict[str, Any]],
    ) -> list[Any]:
        """
        Insert vector records into Milvus.

        Existing chunks from the same source files are removed before
        inserting the new records.

        Args:
            records: Records containing text, metadata, and embeddings.

        Returns:
            IDs returned by Milvus.
        """
        if not records:
            return []

        source_files = {
            record["source_file"] for record in records if record.get("source_file")
        }

        for source_file in source_files:
            self.delete_by_source(source_file)

        result = self.client.insert(
            collection_name=self.collection_name,
            data=records,
        )

        self.client.flush(
            collection_name=self.collection_name,
        )

        logger.info(
            "Inserted %d records into Milvus",
            len(records),
        )

        return result.get("ids", [])

    def search(
        self,
        embedding: list[float],
        limit: int | None = None,
        source_files: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Search for the most similar document chunks.

        Args:
            embedding: Query embedding vector.
            limit: Maximum number of results.
            source_files: If given, restrict the search to chunks from
                these source files only. None/empty searches everything.

        Returns:
            Normalized search results with metadata and scores.
        """
        search_limit = limit or settings.top_k

        filter_expression = ""

        if source_files:
            quoted_files = ", ".join(f'"{_escape_filter_value(f)}"' for f in source_files)
            filter_expression = f"source_file in [{quoted_files}]"

        results = self.client.search(
            collection_name=self.collection_name,
            data=[embedding],
            limit=search_limit,
            filter=filter_expression,
            output_fields=[
                "text",
                "source_file",
                "page_number",
            ],
            search_params={
                "metric_type": "COSINE",
            },
        )

        if not results:
            return []

        normalized_results: list[dict[str, Any]] = []

        for result in results[0]:
            entity = result.get("entity")

            if isinstance(entity, dict):
                text = entity.get("text", "")
                source_file = entity.get(
                    "source_file",
                    "unknown",
                )
                page_number = entity.get(
                    "page_number",
                    0,
                )
            else:
                text = result.get("text", "")
                source_file = result.get(
                    "source_file",
                    "unknown",
                )
                page_number = result.get(
                    "page_number",
                    0,
                )

            normalized_results.append(
                {
                    "id": result.get("id"),
                    "distance": result.get(
                        "distance",
                        0.0,
                    ),
                    "text": text,
                    "source_file": source_file,
                    "page_number": page_number,
                }
            )

        return normalized_results

    def delete_by_source(self, source_file: str) -> None:
        """
        Delete all chunks belonging to a source file.

        Args:
            source_file: Name of the source document to remove.
        """
        expression = f'source_file == "{_escape_filter_value(source_file)}"'

        result = self.client.delete(
            collection_name=self.collection_name,
            filter=expression,
        )

        if isinstance(result, list):
            deleted_count = len(result)
        elif isinstance(result, dict):
            deleted_count = result.get("delete_count", 0)
        else:
            deleted_count = 0

        if deleted_count:
            logger.info(
                "Deleted %d existing chunks for %s",
                deleted_count,
                source_file,
            )

    def delete_collection(self) -> None:
        """Delete the current Milvus collection."""
        if self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)

            logger.info(
                "Deleted Milvus collection: %s",
                self.collection_name,
            )


# Milvus Lite embeds its own local server per MilvusClient. Two independent
# clients opening the same collection in one process race on that embedded
# server's startup and can segfault, so ingestion and retrieval must share
# this single instance rather than each constructing their own MilvusStore.
vector_store = MilvusStore()
