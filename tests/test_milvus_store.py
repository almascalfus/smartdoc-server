"""
Real (non-mocked) Milvus integration tests for the source_files search
filter - this is the one layer where the filter expression itself needs
to be exercised against actual Milvus, rather than mocked away like
retriever.retrieve() is everywhere else in the suite. Uses the same
disposable per-test-run Milvus Lite file set up in conftest.py.
"""

from backend.services.embeddings import generate_embedding
from backend.services.milvus_store import vector_store


def _insert_chunk(chunk_id: int, text: str, source_file: str, page_number: int = 1) -> None:
    vector_store.insert(
        [
            {
                "id": chunk_id,
                "text": text,
                "source_file": source_file,
                "page_number": page_number,
                "embedding": generate_embedding(text),
            }
        ]
    )


def test_search_without_source_files_returns_matches_from_any_document():
    _insert_chunk(9001, "Refunds take 14 days.", "policy.pdf")
    _insert_chunk(9002, "The office WiFi password is on the whiteboard.", "it-faq.pdf")

    results = vector_store.search(embedding=generate_embedding("How long do refunds take?"), limit=10)

    source_files = {r["source_file"] for r in results}
    assert "policy.pdf" in source_files
    assert "it-faq.pdf" in source_files

    vector_store.delete_by_source("policy.pdf")
    vector_store.delete_by_source("it-faq.pdf")


def test_search_with_source_files_only_returns_matches_from_those_documents():
    _insert_chunk(9003, "Refunds take 14 days.", "policy.pdf")
    _insert_chunk(9004, "Refunds are processed by the finance team.", "it-faq.pdf")

    results = vector_store.search(
        embedding=generate_embedding("How long do refunds take?"),
        limit=10,
        source_files=["policy.pdf"],
    )

    assert len(results) > 0
    assert {r["source_file"] for r in results} == {"policy.pdf"}

    vector_store.delete_by_source("policy.pdf")
    vector_store.delete_by_source("it-faq.pdf")


def test_search_with_an_unmatched_source_file_returns_nothing():
    _insert_chunk(9005, "Refunds take 14 days.", "policy.pdf")

    results = vector_store.search(
        embedding=generate_embedding("How long do refunds take?"),
        limit=10,
        source_files=["some-other-file.pdf"],
    )

    assert results == []

    vector_store.delete_by_source("policy.pdf")


def test_search_with_multiple_source_files_returns_matches_from_any_of_them():
    _insert_chunk(9006, "Refunds take 14 days.", "policy.pdf")
    _insert_chunk(9007, "Refunds are processed by the finance team.", "handbook.docx")
    _insert_chunk(9008, "The cafeteria menu rotates weekly.", "unrelated.pdf")

    results = vector_store.search(
        embedding=generate_embedding("How long do refunds take?"),
        limit=10,
        source_files=["policy.pdf", "handbook.docx"],
    )

    source_files = {r["source_file"] for r in results}
    assert source_files == {"policy.pdf", "handbook.docx"}
    assert "unrelated.pdf" not in source_files

    vector_store.delete_by_source("policy.pdf")
    vector_store.delete_by_source("handbook.docx")
    vector_store.delete_by_source("unrelated.pdf")


def test_search_source_file_filter_escapes_quotes_safely():
    """A filename containing a double quote shouldn't break out of the
    generated filter expression."""
    tricky_name = 'weird"name.pdf'
    _insert_chunk(9009, "Some tricky content.", tricky_name)

    results = vector_store.search(
        embedding=generate_embedding("Some tricky content."),
        limit=10,
        source_files=[tricky_name],
    )

    assert len(results) == 1
    assert results[0]["source_file"] == tricky_name

    vector_store.delete_by_source(tricky_name)
