"""
Starter-question suggestion tests.

OpenAI is mocked throughout, same approach as test_rag.py: these tests
should never make a real network call or depend on a real API key.
"""

from unittest.mock import patch

import pytest
from openai import OpenAIError

from backend.db.models import Document, DocumentStatus
from backend.services.suggestions import suggestion_service


class _FakeOpenAIResponse:
    def __init__(self, output_text: str) -> None:
        self.output_text = output_text


def _mock_llm(output_text=None, side_effect=None):
    if side_effect is not None:
        return patch.object(suggestion_service.client.responses, "create", side_effect=side_effect)
    return patch.object(
        suggestion_service.client.responses,
        "create",
        return_value=_FakeOpenAIResponse(output_text),
    )


@pytest.fixture(autouse=True)
def _clear_suggestion_cache():
    """Results are cached per filename set (see SuggestionService), which
    would otherwise leak a mocked response from one test into the next."""
    suggestion_service._starter_questions_cached.cache_clear()
    yield
    suggestion_service._starter_questions_cached.cache_clear()


# ---------------------------------------------------------------------------
# SuggestionService.starter_questions
# ---------------------------------------------------------------------------


def test_no_documents_returns_no_suggestions_without_calling_the_llm():
    with _mock_llm(output_text="should never be used") as fake_llm:
        questions = suggestion_service.starter_questions([])

    assert questions == []
    fake_llm.assert_not_called()


def test_starter_questions_are_parsed_from_the_llm_response():
    output_text = (
        "What is our vacation policy?\n"
        "How do I request IT support?\n"
        "What safety checks are required for equipment?"
    )

    with _mock_llm(output_text=output_text):
        questions = suggestion_service.starter_questions(["hr-policy.pdf", "IT-manual.docx"])

    assert questions == [
        "What is our vacation policy?",
        "How do I request IT support?",
        "What safety checks are required for equipment?",
    ]


def test_starter_questions_are_cached_per_filename_set():
    with _mock_llm(output_text="Question one?") as fake_llm:
        first = suggestion_service.starter_questions(["a.pdf", "b.pdf"])
        second = suggestion_service.starter_questions(["b.pdf", "a.pdf"])  # same set, different order

    assert first == second == ["Question one?"]
    fake_llm.assert_called_once()  # second call served from cache, no second LLM call


def test_a_different_filename_set_is_not_served_from_the_other_sets_cache():
    with _mock_llm(output_text="Question one?") as fake_llm:
        suggestion_service.starter_questions(["a.pdf"])
        suggestion_service.starter_questions(["a.pdf", "c.pdf"])

    assert fake_llm.call_count == 2


def test_llm_failure_returns_no_suggestions_instead_of_raising():
    with _mock_llm(side_effect=OpenAIError("boom")):
        questions = suggestion_service.starter_questions(["a.pdf"])

    assert questions == []


# ---------------------------------------------------------------------------
# GET /suggested-questions
# ---------------------------------------------------------------------------


def test_suggested_questions_endpoint_uses_only_indexed_documents(db, client, user_headers, regular_user):
    db.add_all(
        [
            Document(
                filename="indexed.pdf",
                file_type=".pdf",
                status=DocumentStatus.INDEXED,
                uploaded_by=regular_user.id,
            ),
            Document(
                filename="still-processing.pdf",
                file_type=".pdf",
                status=DocumentStatus.PROCESSING,
                uploaded_by=regular_user.id,
            ),
        ]
    )
    db.commit()

    with patch.object(
        suggestion_service,
        "starter_questions",
        return_value=["What does the indexed document cover?"],
    ) as fake_starter_questions:
        response = client.get("/suggested-questions", headers=user_headers)

    assert response.status_code == 200
    assert response.json() == {"questions": ["What does the indexed document cover?"]}
    fake_starter_questions.assert_called_once_with(["indexed.pdf"])


def test_suggested_questions_endpoint_returns_empty_list_with_no_documents(client, user_headers):
    response = client.get("/suggested-questions", headers=user_headers)

    assert response.status_code == 200
    assert response.json() == {"questions": []}
