from unittest.mock import patch

import pytest

from backend.services.retriever import retriever


def _mock_search(results):
    return patch.object(retriever.vector_store, "search", return_value=results)


def test_retrieve_rejects_an_empty_query():
    with pytest.raises(ValueError):
        retriever.retrieve(query="   ")


def test_retrieve_passes_source_files_through_to_vector_store_search():
    with _mock_search([]) as fake_search:
        retriever.retrieve(query="a question", source_files=["a.pdf", "b.pdf"])

    fake_search.assert_called_once()
    assert fake_search.call_args.kwargs["source_files"] == ["a.pdf", "b.pdf"]


def test_retrieve_defaults_source_files_to_none():
    with _mock_search([]) as fake_search:
        retriever.retrieve(query="a question")

    assert fake_search.call_args.kwargs["source_files"] is None
