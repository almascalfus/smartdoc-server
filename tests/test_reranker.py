from unittest.mock import patch

from backend.services.reranker import rerank


def _mock_model(scores):
    fake_model = type("FakeCrossEncoder", (), {"predict": lambda self, pairs: scores})()
    return patch("backend.services.reranker.get_reranker_model", return_value=fake_model)


def test_rerank_returns_empty_list_for_no_candidates():
    with _mock_model([]) as fake_get_model:
        result = rerank("a question", [], top_k=5)

    assert result == []
    # No point loading the model when there's nothing to score.
    fake_get_model.assert_not_called()


def test_rerank_reorders_candidates_by_cross_encoder_score():
    candidates = [
        {"text": "irrelevant boilerplate", "source_file": "a.pdf"},
        {"text": "the actually relevant passage", "source_file": "a.pdf"},
        {"text": "somewhat relevant", "source_file": "a.pdf"},
    ]

    # Embedding order (as passed in) ranks the irrelevant chunk first;
    # the cross-encoder should flip that.
    with _mock_model([0.1, 0.9, 0.5]):
        result = rerank("a question", candidates, top_k=3)

    assert [c["text"] for c in result] == [
        "the actually relevant passage",
        "somewhat relevant",
        "irrelevant boilerplate",
    ]


def test_rerank_truncates_to_top_k():
    candidates = [
        {"text": "first", "source_file": "a.pdf"},
        {"text": "second", "source_file": "a.pdf"},
        {"text": "third", "source_file": "a.pdf"},
    ]

    with _mock_model([0.3, 0.9, 0.6]):
        result = rerank("a question", candidates, top_k=2)

    assert [c["text"] for c in result] == ["second", "third"]


def test_rerank_leaves_candidate_dicts_unmodified():
    candidates = [{"text": "chunk text", "source_file": "a.pdf", "distance": 0.42}]

    with _mock_model([0.7]):
        result = rerank("a question", candidates, top_k=1)

    assert result[0] == {"text": "chunk text", "source_file": "a.pdf", "distance": 0.42}
