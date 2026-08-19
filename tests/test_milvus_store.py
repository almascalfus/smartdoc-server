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


def test_get_by_source_returns_every_chunk_for_that_file_with_no_vector_search():
    # insert()'s replace-on-re-index behavior (see its docstring) deletes
    # a source file's existing chunks before inserting new ones - so both
    # of this file's rows must go in via one insert() call, like real
    # multi-row ingestion does, not two separate single-row calls.
    vector_store.insert(
        [
            {
                "id": 9010,
                "text": "Row one.",
                "source_file": "sheet.xlsx",
                "page_number": 1,
                "embedding": generate_embedding("Row one."),
            },
            {
                "id": 9011,
                "text": "Row two.",
                "source_file": "sheet.xlsx",
                "page_number": 2,
                "embedding": generate_embedding("Row two."),
            },
        ]
    )
    _insert_chunk(9012, "Unrelated file's content.", "other.pdf", page_number=1)

    records = vector_store.get_by_source("sheet.xlsx")

    assert {record["text"] for record in records} == {"Row one.", "Row two."}
    assert all(record["source_file"] == "sheet.xlsx" for record in records)

    vector_store.delete_by_source("sheet.xlsx")
    vector_store.delete_by_source("other.pdf")


def test_get_by_source_returns_nothing_for_an_unindexed_file():
    assert vector_store.get_by_source("does-not-exist.pdf") == []


def test_list_source_files_returns_the_distinct_indexed_filenames():
    # Same reason as above - both policy.pdf rows go in via one insert()
    # call so the second doesn't wipe the first via insert()'s
    # replace-on-re-index behavior.
    vector_store.insert(
        [
            {
                "id": 9013,
                "text": "Chunk one.",
                "source_file": "policy.pdf",
                "page_number": 1,
                "embedding": generate_embedding("Chunk one."),
            },
            {
                "id": 9014,
                "text": "Chunk two.",
                "source_file": "policy.pdf",
                "page_number": 2,
                "embedding": generate_embedding("Chunk two."),
            },
        ]
    )
    _insert_chunk(9015, "Chunk three.", "handbook.docx", page_number=1)

    filenames = vector_store.list_source_files()

    assert "policy.pdf" in filenames
    assert "handbook.docx" in filenames
    # Distinct, not one entry per chunk.
    assert filenames.count("policy.pdf") == 1

    vector_store.delete_by_source("policy.pdf")
    vector_store.delete_by_source("handbook.docx")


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
