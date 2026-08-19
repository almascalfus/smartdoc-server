from unittest.mock import patch

import pytest

from backend.core.config import settings
from backend.services.retriever import retriever


def _mock_search(results):
    return patch.object(retriever.vector_store, "search", return_value=results)


def _mock_rerank(side_effect=None, return_value=None):
    # rerank() itself is exercised in test_reranker.py - here we just
    # need to observe what the retriever hands it and control what it
    # hands back.
    if side_effect is not None:
        return patch("backend.services.retriever.rerank", side_effect=side_effect)
    return patch("backend.services.retriever.rerank", return_value=return_value or [])


def test_retrieve_rejects_an_empty_query():
    with pytest.raises(ValueError):
        retriever.retrieve(query="   ")


def test_retrieve_passes_source_files_through_to_vector_store_search():
    with _mock_search([]) as fake_search, _mock_rerank():
        retriever.retrieve(query="a question", source_files=["a.pdf", "b.pdf"])

    fake_search.assert_called_once()
    assert fake_search.call_args.kwargs["source_files"] == ["a.pdf", "b.pdf"]


def test_retrieve_defaults_source_files_to_none():
    with _mock_search([]) as fake_search, _mock_rerank():
        retriever.retrieve(query="a question")

    assert fake_search.call_args.kwargs["source_files"] is None


def test_retrieve_requests_a_wider_pool_than_top_k():
    # The candidate pool fed to reranking should be wider than the final
    # top_k - that's the whole point of reranking over a bigger pool.
    with _mock_search([]) as fake_search, _mock_rerank():
        retriever.retrieve(query="a question", top_k=3)

    assert fake_search.call_args.kwargs["limit"] > 3


def test_retrieve_discards_candidates_below_similarity_threshold_before_reranking():
    results = [
        {"distance": 0.9, "text": "relevant", "source_file": "a.pdf", "page_number": 1},
        {"distance": 0.1, "text": "irrelevant", "source_file": "a.pdf", "page_number": 2},
    ]

    with _mock_search(results), _mock_rerank(side_effect=lambda q, candidates, top_k: candidates[:top_k]) as fake_rerank:
        retriever.retrieve(query="a question", top_k=5)

    passed_candidates = fake_rerank.call_args.args[1]
    assert len(passed_candidates) == 1
    assert passed_candidates[0]["text"] == "relevant"


def test_retrieve_returns_chunks_in_the_order_reranking_produced():
    results = [
        {"distance": 0.9, "text": "first by embedding", "source_file": "a.pdf", "page_number": 1},
        {"distance": 0.8, "text": "actually most relevant", "source_file": "a.pdf", "page_number": 2},
    ]
    # Reverse the embedding-similarity order, as a real rerank would.
    reordered = [results[1], results[0]]

    with _mock_search(results), _mock_rerank(return_value=reordered):
        chunks = retriever.retrieve(query="a question", top_k=5)

    assert [chunk.text for chunk in chunks] == ["actually most relevant", "first by embedding"]


def test_retrieve_passes_top_k_through_to_rerank():
    results = [{"distance": 0.9, "text": "chunk", "source_file": "a.pdf", "page_number": 1}]

    with _mock_search(results), _mock_rerank(side_effect=lambda q, candidates, top_k: candidates[:top_k]) as fake_rerank:
        retriever.retrieve(query="a question", top_k=2)

    assert fake_rerank.call_args.kwargs["top_k"] == 2


# ---------------------------------------------------------------------------
# Small-scope exhaustive retrieval
#
# When a search is scoped to specific documents and that scoped pool is
# small, the similarity threshold and top_k trimming are both skipped -
# an aggregate question ("how many rows are there?") needs every chunk a
# small, explicitly-named document has, not just the ones that happen to
# score above a semantic-similarity floor tuned for open, whole-
# knowledge-base search. See Retriever.retrieve()'s docstring.
# ---------------------------------------------------------------------------


def test_small_scoped_pool_skips_the_similarity_threshold(monkeypatch):
    monkeypatch.setattr(settings, "small_scope_exhaustive_cutoff", 10)

    # One candidate clearly below the similarity threshold - in an
    # unscoped search this would be discarded before reranking.
    results = [
        {"distance": 0.9, "text": "high similarity", "source_file": "sheet.xlsx", "page_number": 2},
        {"distance": 0.01, "text": "low similarity", "source_file": "sheet.xlsx", "page_number": 3},
    ]

    with _mock_search(results), _mock_rerank(side_effect=lambda q, candidates, top_k: candidates[:top_k]) as fake_rerank:
        chunks = retriever.retrieve(query="how many rows are there?", source_files=["sheet.xlsx"])

    passed_candidates = fake_rerank.call_args.args[1]
    assert len(passed_candidates) == 2  # both, including the low-similarity one
    assert len(chunks) == 2


def test_small_scoped_pool_is_not_trimmed_to_top_k(monkeypatch):
    monkeypatch.setattr(settings, "small_scope_exhaustive_cutoff", 10)

    results = [
        {"distance": 0.9, "text": f"row {i}", "source_file": "sheet.xlsx", "page_number": i}
        for i in range(2, 8)  # 6 rows - more than the default top_k of 5
    ]

    with _mock_search(results), _mock_rerank(side_effect=lambda q, candidates, top_k: candidates[:top_k]):
        chunks = retriever.retrieve(query="list everyone", source_files=["sheet.xlsx"])

    assert len(chunks) == 6


def test_scoped_pool_larger_than_cutoff_uses_the_normal_threshold_and_top_k_path(monkeypatch):
    monkeypatch.setattr(settings, "small_scope_exhaustive_cutoff", 1)

    results = [
        {"distance": 0.9, "text": "relevant", "source_file": "big.pdf", "page_number": 1},
        {"distance": 0.1, "text": "irrelevant", "source_file": "big.pdf", "page_number": 2},
    ]

    with _mock_search(results), _mock_rerank(side_effect=lambda q, candidates, top_k: candidates[:top_k]) as fake_rerank:
        retriever.retrieve(query="a question", source_files=["big.pdf"], top_k=5)

    # Pool (2) exceeds the cutoff (1) - falls back to threshold filtering,
    # so the low-similarity candidate is discarded rather than kept.
    passed_candidates = fake_rerank.call_args.args[1]
    assert len(passed_candidates) == 1
    assert passed_candidates[0]["text"] == "relevant"


def test_scoped_search_uses_the_wider_scoped_search_limit():
    with _mock_search([]) as fake_search, _mock_rerank():
        retriever.retrieve(query="a question", source_files=["sheet.xlsx"], top_k=3)

    assert fake_search.call_args.kwargs["limit"] == settings.scoped_search_limit


# ---------------------------------------------------------------------------
# Document overview sampling (for "summarize this document" requests)
# ---------------------------------------------------------------------------


def _mock_get_by_source(records):
    return patch.object(retriever.vector_store, "get_by_source", return_value=records)


def test_document_overview_returns_empty_when_the_file_has_no_chunks():
    with _mock_get_by_source([]):
        chunks = retriever.retrieve_document_overview("empty.pdf", sample_size=10)

    assert chunks == []


def test_document_overview_returns_every_chunk_when_under_the_sample_size():
    records = [
        {"text": "page 2", "source_file": "a.pdf", "page_number": 2},
        {"text": "page 1", "source_file": "a.pdf", "page_number": 1},
    ]

    with _mock_get_by_source(records):
        chunks = retriever.retrieve_document_overview("a.pdf", sample_size=10)

    # Sorted into page order rather than left in whatever order the store returned.
    assert [chunk.page_number for chunk in chunks] == [1, 2]
    # Not similarity-ranked - every chunk gets the same, fully-confident score.
    assert all(chunk.score == 1.0 for chunk in chunks)


def test_document_overview_samples_evenly_when_over_the_sample_size():
    records = [{"text": f"page {i}", "source_file": "big.pdf", "page_number": i} for i in range(1, 101)]

    with _mock_get_by_source(records):
        chunks = retriever.retrieve_document_overview("big.pdf", sample_size=10)

    assert len(chunks) == 10
    # Spread across the whole document, not just its first 10 pages.
    pages = [chunk.page_number for chunk in chunks]
    assert pages == sorted(pages)
    assert pages[0] < 15
    assert pages[-1] > 85


def test_list_indexed_files_delegates_to_the_vector_store():
    with patch.object(retriever.vector_store, "list_source_files", return_value=["a.pdf", "b.pdf"]) as fake_list:
        filenames = retriever.list_indexed_files()

    fake_list.assert_called_once()
    assert filenames == ["a.pdf", "b.pdf"]


def test_unscoped_search_never_uses_the_exhaustive_path_even_with_few_results(monkeypatch):
    """An unscoped (whole-knowledge-base) search has no small, bounded
    pool to be exhaustive over - a small *result count* here just means
    little matched, not that every chunk in the corpus was seen."""
    monkeypatch.setattr(settings, "small_scope_exhaustive_cutoff", 10)

    results = [{"distance": 0.1, "text": "barely relevant", "source_file": "a.pdf", "page_number": 1}]

    with _mock_search(results), _mock_rerank(side_effect=lambda q, candidates, top_k: candidates[:top_k]) as fake_rerank:
        chunks = retriever.retrieve(query="a question")

    # The threshold path still ran - the low-similarity candidate was discarded.
    assert fake_rerank.call_args.args[1] == []
    assert chunks == []
