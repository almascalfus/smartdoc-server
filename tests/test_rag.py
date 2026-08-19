"""
Phase 6 - RAG tests.

Question -> Retriever -> RAGChain -> Answer, testing RAGChain directly
with the retriever and OpenAI client mocked. Milvus and the embedding
model live inside `retriever.retrieve()`, so mocking that one method
mocks both at once, per RAGChain's actual dependency (it never calls
Milvus or the embedding model itself - only through the retriever).

OpenAI is mocked everywhere in this file - these tests should never
make a real network call or depend on a real API key.
"""

from unittest.mock import patch

import pytest
from openai import OpenAIError

from backend.core.config import settings
from backend.core.prompts import NO_CONTEXT_ANSWER, SMALL_TALK_MARKER
from backend.db.models import Document, DocumentStatus
from backend.services.rag_chain import LLMGenerationError, rag_chain
from backend.services.retriever import RetrievedChunk


class _FakeOpenAIResponse:
    def __init__(self, output_text: str) -> None:
        self.output_text = output_text


def _mock_retrieve(chunks):
    return patch.object(rag_chain.retriever, "retrieve", return_value=chunks)


def _mock_llm(output_text=None, side_effect=None):
    if side_effect is not None:
        return patch.object(rag_chain.client.responses, "create", side_effect=side_effect)
    return patch.object(
        rag_chain.client.responses,
        "create",
        return_value=_FakeOpenAIResponse(output_text),
    )


def _mock_llm_sequence(*output_texts):
    """Mock consecutive OpenAI calls (answer, then follow-ups) with distinct
    responses, in order."""
    return patch.object(
        rag_chain.client.responses,
        "create",
        side_effect=[_FakeOpenAIResponse(text) for text in output_texts],
    )


# ---------------------------------------------------------------------------
# Question validation
# ---------------------------------------------------------------------------


def test_ask_empty_question_is_rejected_by_the_api(client, user_headers):
    response = client.post("/ask", headers=user_headers, json={"question": ""})

    assert response.status_code == 422


def test_ragchain_rejects_a_whitespace_only_question_directly():
    """RAGChain guards against this itself too, independent of the API
    schema's min_length check."""
    with pytest.raises(ValueError):
        rag_chain.ask("   ")


# ---------------------------------------------------------------------------
# Small talk (greetings, thanks, farewells)
#
# Handled by the system prompt's own "Greetings and small talk" rule
# (backend/core/prompts.py), not a keyword/regex pre-filter in code - the
# model is always called, even with zero retrieved chunks, so it can
# recognize small talk by actual language understanding rather than a
# fixed pattern list that breaks on every unanticipated phrasing. These
# tests simulate the model's decision via its mocked reply - the real
# classification is the prompt's job, not these tests'.
# ---------------------------------------------------------------------------


def test_greeting_with_no_matching_chunks_gets_no_confidence_badge():
    with _mock_retrieve([]) as fake_retrieve, _mock_llm(output_text=f"{SMALL_TALK_MARKER} Hello! How can I help?"):
        response = rag_chain.ask("hii")

    fake_retrieve.assert_called_once()  # still retrieves - just finds nothing
    assert response.answer == "Hello! How can I help?"  # marker stripped
    assert response.sources == []
    assert response.confidence is None
    assert response.followups == []


def test_greeting_gets_no_confidence_badge_even_if_a_chunk_was_coincidentally_retrieved():
    """Regression test: a short message like "hii" can, by coincidence,
    still score just above the retrieval similarity threshold against
    some unrelated chunk. Whether the reply is small talk must be judged
    by the model's own marker, not by "were there any chunks" - the
    latter would mislabel this as a grounded (if low-confidence) answer
    instead of the greeting reply it actually is."""
    chunks = [RetrievedChunk(text="unrelated content", source_file="other.pdf", page_number=1, score=0.26)]

    with _mock_retrieve(chunks), _mock_llm(output_text=f"{SMALL_TALK_MARKER} Hello! How can I help?"):
        response = rag_chain.ask("hii")

    assert response.answer == "Hello! How can I help?"
    assert response.sources == []
    assert response.confidence is None
    assert response.followups == []


def test_gibberish_with_no_matching_chunks_falls_back_to_no_context_answer():
    """Unlike a greeting, gibberish has no small-talk reply to give - the
    model falls through the prompt's rules to the fixed fallback
    sentence, same as any other unanswerable question."""
    with _mock_retrieve([]), _mock_llm(output_text=NO_CONTEXT_ANSWER):
        response = rag_chain.ask("rhrhe")

    assert response.answer == NO_CONTEXT_ANSWER
    assert response.sources == []
    assert response.confidence == "low"
    assert response.followups == []


# ---------------------------------------------------------------------------
# No relevant chunks
# ---------------------------------------------------------------------------


def test_no_relevant_chunks_still_calls_the_llm():
    """Chunks alone don't decide the answer anymore - the model itself
    sees the (empty) context and the question, and decides between a
    small-talk reply and the NO_CONTEXT_ANSWER fallback per the prompt's
    rules. This test's mocked reply simulates the fallback case."""
    with _mock_retrieve([]), _mock_llm(output_text=NO_CONTEXT_ANSWER) as fake_llm:
        response = rag_chain.ask("What is the meaning of life?")

    assert response.answer == NO_CONTEXT_ANSWER
    assert response.sources == []
    assert response.confidence == "low"
    fake_llm.assert_called_once()


# ---------------------------------------------------------------------------
# Relevant question -> answer with sources
# ---------------------------------------------------------------------------


def test_relevant_question_returns_answer_with_sources():
    chunks = [
        RetrievedChunk(text="Refunds take 14 days.", source_file="policy.pdf", page_number=2, score=0.8),
    ]

    with _mock_retrieve(chunks), _mock_llm(output_text="Refunds take 14 days."):
        response = rag_chain.ask("How long do refunds take?")

    assert response.answer == "Refunds take 14 days."
    assert len(response.sources) == 1
    assert response.sources[0].source_file == "policy.pdf"
    assert response.sources[0].page_number == 2
    assert response.sources[0].score == 0.8
    assert response.confidence == "high"


def test_ask_passes_source_files_through_to_the_retriever():
    chunks = [RetrievedChunk(text="chunk", source_file="a.pdf", page_number=1, score=0.9)]

    # retrieve() is also called once per candidate follow-up (see
    # RAGChain._generate_followups), so this only checks the *first* call -
    # the one for the main question itself.
    with _mock_retrieve(chunks) as fake_retrieve, _mock_llm_sequence("An answer.", "A follow-up?"):
        rag_chain.ask("A question", source_files=["a.pdf"])

    assert fake_retrieve.call_args_list[0].kwargs == {
        "query": "A question",
        "top_k": None,
        "source_files": ["a.pdf"],
    }


def test_ask_defaults_source_files_to_none():
    chunks = [RetrievedChunk(text="chunk", source_file="a.pdf", page_number=1, score=0.9)]

    with _mock_retrieve(chunks) as fake_retrieve, _mock_llm_sequence("An answer.", "A follow-up?"):
        rag_chain.ask("A question")

    assert fake_retrieve.call_args_list[0].kwargs == {
        "query": "A question",
        "top_k": None,
        "source_files": None,
    }


def test_sources_include_filename_and_pdf_page_number_and_are_deduplicated():
    chunks = [
        RetrievedChunk(text="chunk 1", source_file="hr-policy.pdf", page_number=3, score=0.9),
        RetrievedChunk(text="chunk 2", source_file="hr-policy.pdf", page_number=3, score=0.85),  # duplicate source
        # Close enough to the best score to both be cited (see the
        # citation-relative-margin tests below for the "too far below
        # the best match" case) - this test is about dedup, not margins.
        RetrievedChunk(text="chunk 3", source_file="handbook.docx", page_number=None, score=0.82),
    ]

    with _mock_retrieve(chunks), _mock_llm(output_text="Some grounded answer."):
        response = rag_chain.ask("What does the handbook say?")

    assert len(response.sources) == 2  # the duplicate hr-policy.pdf chunk collapses into one source

    by_file = {source.source_file: source.page_number for source in response.sources}
    assert by_file["hr-policy.pdf"] == 3
    assert by_file["handbook.docx"] is None

    scores_by_file = {source.source_file: source.score for source in response.sources}
    assert scores_by_file["hr-policy.pdf"] == 0.9  # the higher of the two duplicate scores wins

    text_by_file = {source.source_file: source.text for source in response.sources}
    assert text_by_file["hr-policy.pdf"] == "chunk 1"  # the text of the higher-scoring duplicate wins too
    assert text_by_file["handbook.docx"] == "chunk 3"


def test_sources_exclude_chunks_below_the_similarity_threshold():
    """Regression test: a small scoped search (see Retriever.retrieve())
    can hand every chunk a small document has to the LLM, so an
    aggregate question can be answered correctly - but citing all of
    them for a single-fact lookup implies barely-related rows backed an
    answer that really only came from one. Only chunks clearing the
    normal relevance floor should be shown as sources, even though every
    chunk still reaches the LLM."""
    chunks = [
        RetrievedChunk(text="Gaston's row", source_file="sheet.xlsx", page_number=7, score=0.52),
        RetrievedChunk(text="Unrelated row 1", source_file="sheet.xlsx", page_number=2, score=0.14),
        RetrievedChunk(text="Unrelated row 2", source_file="sheet.xlsx", page_number=3, score=0.16),
    ]

    with _mock_retrieve(chunks), _mock_llm_sequence("Gaston's date is 21/05/2015.", "A follow-up?"):
        response = rag_chain.ask("What is the date associated with Gaston Brumm's record?")

    assert len(response.sources) == 1
    assert response.sources[0].text == "Gaston's row"


def test_sources_fall_back_to_the_best_chunk_when_none_clear_the_threshold():
    """An answer should never be shown with zero cited sources just
    because every retrieved chunk happened to score low."""
    chunks = [
        RetrievedChunk(text="Weak match 1", source_file="sheet.xlsx", page_number=2, score=0.10),
        RetrievedChunk(text="Weak match 2", source_file="sheet.xlsx", page_number=3, score=0.18),
    ]

    with _mock_retrieve(chunks), _mock_llm_sequence("Best guess answer.", "A follow-up?"):
        response = rag_chain.ask("An obscure question")

    assert len(response.sources) == 1


def test_sources_exclude_chunks_too_far_below_the_best_match_even_above_the_similarity_threshold():
    """Regression test: an exhaustive scoped search over one focused
    document (e.g. a whole presentation) can hand the LLM a couple
    dozen chunks that all loosely clear the ordinary similarity
    threshold just by being on the same general topic - a slide
    tangentially related to "Progressive Web Apps" scores similarly to
    one on database migrations, since both are far more similar to
    that phrase than truly unrelated text is. Citing all of them for
    "what is the main topic of this presentation?" falsely implies
    every one of them specifically backed the answer. Only chunks
    within `citation_relative_margin` of the best match should be
    cited, even though every chunk still reaches the LLM."""
    chunks = [
        RetrievedChunk(text="the standout match", source_file="deck.pptx", page_number=3, score=0.78),
        RetrievedChunk(text="loosely on-topic 1", source_file="deck.pptx", page_number=8, score=0.62),
        RetrievedChunk(text="loosely on-topic 2", source_file="deck.pptx", page_number=16, score=0.57),
        RetrievedChunk(text="loosely on-topic 3", source_file="deck.pptx", page_number=7, score=0.33),
    ]

    with _mock_retrieve(chunks), _mock_llm_sequence("The main topic is X.", "A follow-up?"):
        response = rag_chain.ask("What is the main topic of this presentation?")

    assert len(response.sources) == 1
    assert response.sources[0].text == "the standout match"


def test_sources_include_every_chunk_within_the_margin_of_a_close_tie():
    """Several genuinely-tied-best chunks should all be cited together
    - the margin excludes chunks that trail well behind the best
    match, not ones that are essentially just as strong."""
    chunks = [
        RetrievedChunk(text="tied 1", source_file="deck.pptx", page_number=1, score=0.90),
        RetrievedChunk(text="tied 2", source_file="deck.pptx", page_number=2, score=0.88),
        RetrievedChunk(text="tied 3", source_file="deck.pptx", page_number=3, score=0.85),
        RetrievedChunk(text="well behind", source_file="deck.pptx", page_number=4, score=0.40),
    ]

    with _mock_retrieve(chunks), _mock_llm_sequence("An answer drawing on all three.", "A follow-up?"):
        response = rag_chain.ask("A question with several equally strong matches")

    assert {source.text for source in response.sources} == {"tied 1", "tied 2", "tied 3"}


# ---------------------------------------------------------------------------
# Confidence bucketing
# ---------------------------------------------------------------------------


def test_confidence_is_high_when_the_best_chunk_meets_the_high_threshold():
    chunks = [RetrievedChunk(text="chunk", source_file="a.pdf", page_number=1, score=0.55)]

    with _mock_retrieve(chunks), _mock_llm(output_text="An answer."):
        response = rag_chain.ask("A question")

    assert response.confidence == "high"


def test_confidence_is_medium_when_the_best_chunk_is_between_thresholds():
    chunks = [RetrievedChunk(text="chunk", source_file="a.pdf", page_number=1, score=0.4)]

    with _mock_retrieve(chunks), _mock_llm(output_text="An answer."):
        response = rag_chain.ask("A question")

    assert response.confidence == "medium"


def test_confidence_is_low_when_the_best_chunk_barely_clears_the_retrieval_floor():
    chunks = [RetrievedChunk(text="chunk", source_file="a.pdf", page_number=1, score=0.3)]

    with _mock_retrieve(chunks), _mock_llm(output_text="An answer."):
        response = rag_chain.ask("A question")

    assert response.confidence == "low"


def test_confidence_uses_the_best_scoring_chunk_not_the_weakest():
    chunks = [
        RetrievedChunk(text="strong match", source_file="a.pdf", page_number=1, score=0.9),
        RetrievedChunk(text="weak filler", source_file="b.pdf", page_number=1, score=0.26),
    ]

    with _mock_retrieve(chunks), _mock_llm(output_text="An answer."):
        response = rag_chain.ask("A question")

    assert response.confidence == "high"


# ---------------------------------------------------------------------------
# Follow-up question suggestions
# ---------------------------------------------------------------------------


def test_followups_are_generated_for_a_grounded_answer():
    chunks = [
        RetrievedChunk(text="Refunds take 14 days.", source_file="policy.pdf", page_number=2, score=0.8),
    ]
    followup_text = (
        "How do I request a refund?\n"
        "What items are non-refundable?\n"
        "Who approves refund requests?"
    )

    with _mock_retrieve(chunks), _mock_llm_sequence("Refunds take 14 days.", followup_text):
        response = rag_chain.ask("How long do refunds take?")

    assert response.followups == [
        "How do I request a refund?",
        "What items are non-refundable?",
        "Who approves refund requests?",
    ]


def test_followups_are_capped_at_the_configured_maximum():
    chunks = [RetrievedChunk(text="chunk", source_file="a.pdf", page_number=1, score=0.9)]
    followup_text = "\n".join(f"Follow-up question {i}?" for i in range(5))  # more than the cap

    with _mock_retrieve(chunks), _mock_llm_sequence("An answer.", followup_text):
        response = rag_chain.ask("A question")

    assert len(response.followups) == settings.max_followup_questions


def test_followups_strip_leading_numbering_and_bullets():
    chunks = [RetrievedChunk(text="chunk", source_file="a.pdf", page_number=1, score=0.9)]
    followup_text = "1. First question?\n- Second question?\n* Third question?"

    with _mock_retrieve(chunks), _mock_llm_sequence("An answer.", followup_text):
        response = rag_chain.ask("A question")

    assert response.followups == ["First question?", "Second question?", "Third question?"]


def test_no_followups_when_no_chunks_are_retrieved():
    with _mock_retrieve([]), _mock_llm(output_text="unused"):
        response = rag_chain.ask("A question")

    assert response.followups == []


def test_no_followups_when_the_llm_says_it_cannot_answer():
    """No second (follow-up) call is even made here - suggesting follow-ups
    on an answer that itself found nothing relevant wouldn't make sense."""
    chunks = [RetrievedChunk(text="unrelated content", source_file="other.pdf", page_number=1, score=0.3)]

    with _mock_retrieve(chunks), _mock_llm(output_text=NO_CONTEXT_ANSWER) as fake_llm:
        response = rag_chain.ask("What is our vacation policy?")

    assert response.followups == []
    fake_llm.assert_called_once()


def test_followup_generation_failure_does_not_break_the_answer():
    chunks = [RetrievedChunk(text="chunk", source_file="a.pdf", page_number=1, score=0.9)]

    with (
        _mock_retrieve(chunks),
        patch.object(
            rag_chain.client.responses,
            "create",
            side_effect=[_FakeOpenAIResponse("An answer."), OpenAIError("boom")],
        ),
    ):
        response = rag_chain.ask("A question")

    assert response.answer == "An answer."
    assert response.followups == []


def test_followups_unsupported_by_any_real_content_are_discarded():
    """Regression test: the follow-up prompt asks the model to stick to the
    retrieved context, but it doesn't always comply. A suggested follow-up
    should never be shown unless it can itself retrieve something real, so
    clicking one never dead-ends in 'I couldn't find relevant information'
    for a topic that was never actually in the document."""
    main_chunks = [RetrievedChunk(text="Refunds take 14 days.", source_file="policy.pdf", page_number=2, score=0.8)]
    followup_text = (
        "How do I request a refund?\n"
        "What types of electric kitchen machines are covered?\n"
        "Who approves refund requests?"
    )

    # Follow-up candidates are validated concurrently (one retrieval per
    # candidate, run in a thread pool), so their `retrieve()` calls can
    # land in any order - respond by query text rather than call order.
    chunks_by_query = {
        "How long do refunds take?": main_chunks,
        "How do I request a refund?": [
            RetrievedChunk(text="Fill out form R-1.", source_file="policy.pdf", page_number=3, score=0.6)
        ],
        # "electric kitchen machines" - nothing in this document supports it
        "What types of electric kitchen machines are covered?": [],
        "Who approves refund requests?": [
            RetrievedChunk(text="Approved by finance.", source_file="policy.pdf", page_number=4, score=0.5)
        ],
    }

    with (
        patch.object(
            rag_chain.retriever,
            "retrieve",
            side_effect=lambda query, **_: chunks_by_query[query],
        ),
        _mock_llm_sequence("Refunds take 14 days.", followup_text),
    ):
        response = rag_chain.ask("How long do refunds take?")

    assert response.followups == ["How do I request a refund?", "Who approves refund requests?"]


def test_followup_validation_is_scoped_the_same_way_as_the_original_question():
    chunks = [RetrievedChunk(text="chunk", source_file="a.pdf", page_number=1, score=0.9)]

    with (
        patch.object(rag_chain.retriever, "retrieve", return_value=chunks) as fake_retrieve,
        _mock_llm_sequence("An answer.", "A follow-up?"),
    ):
        rag_chain.ask("A question", source_files=["a.pdf"])

    # Second call is the follow-up candidate's validation retrieval.
    assert fake_retrieve.call_args_list[1].kwargs == {
        "query": "A follow-up?",
        "source_files": ["a.pdf"],
    }


# ---------------------------------------------------------------------------
# Irrelevant question: chunks retrieved, but the LLM says it can't answer
# ---------------------------------------------------------------------------


def test_llm_saying_not_available_clears_sources_even_with_retrieved_chunks():
    """Regression test: chunks passing the similarity threshold does not
    guarantee they actually answer the question. When the LLM says so
    (by returning NO_CONTEXT_ANSWER verbatim, per the system prompt's
    rules), no sources should be cited."""
    chunks = [
        RetrievedChunk(text="unrelated content", source_file="other.pdf", page_number=1, score=0.3),
    ]

    with _mock_retrieve(chunks), _mock_llm(output_text=NO_CONTEXT_ANSWER):
        response = rag_chain.ask("What is our vacation policy?")

    assert response.answer == NO_CONTEXT_ANSWER
    assert response.sources == []
    # Not grounded in anything cited, regardless of the (unused) chunk's score.
    assert response.confidence == "low"


# ---------------------------------------------------------------------------
# "Summarize this document" requests
#
# These have no specific fact for similarity search to match, so they're
# routed to Retriever.retrieve_document_overview() instead of the normal
# retrieve() path - see RAGChain._retrieve_chunks()/_resolve_overview_target().
# ---------------------------------------------------------------------------


def _mock_overview(chunks):
    return patch.object(rag_chain.retriever, "retrieve_document_overview", return_value=chunks)


def _mock_indexed_files(filenames):
    return patch.object(rag_chain.retriever, "list_indexed_files", return_value=filenames)


def _mock_no_followups():
    # Follow-up validation also calls retriever.retrieve() (to check each
    # candidate has supporting content) - irrelevant to what these tests
    # are checking, so it's stubbed out to keep the retrieve()
    # call-count assertions below about the *main* retrieval only.
    return patch.object(rag_chain, "_generate_followups", return_value=[])


def test_summarize_request_naming_a_document_uses_the_overview_path():
    chunks = [
        RetrievedChunk(text="page 1 content", source_file="HR Policy Manual 2023 1.pdf", page_number=1, score=1.0),
        RetrievedChunk(text="page 90 content", source_file="HR Policy Manual 2023 1.pdf", page_number=90, score=1.0),
    ]

    with (
        _mock_indexed_files(["HR Policy Manual 2023 1.pdf", "other.pdf"]),
        _mock_overview(chunks) as fake_overview,
        _mock_retrieve([]) as fake_retrieve,
        _mock_no_followups(),
        _mock_llm(output_text="A full summary."),
    ):
        response = rag_chain.ask("Summarise the HR Policy Manual 2023 1.pdf for me")

    fake_overview.assert_called_once_with(
        "HR Policy Manual 2023 1.pdf", sample_size=settings.overview_sample_size
    )
    fake_retrieve.assert_not_called()
    assert response.answer == "A full summary."
    assert response.confidence == "high"  # score=1.0 on both sampled chunks
    assert {source.page_number for source in response.sources} == {1, 90}


def test_overview_request_scoped_to_a_single_document_uses_that_document():
    chunks = [RetrievedChunk(text="content", source_file="policy.pdf", page_number=1, score=1.0)]

    with (
        _mock_overview(chunks) as fake_overview,
        _mock_retrieve([]) as fake_retrieve,
        _mock_no_followups(),
        _mock_llm(output_text="A summary."),
    ):
        rag_chain.ask("Give me an overview of this", source_files=["policy.pdf"])

    fake_overview.assert_called_once_with("policy.pdf", sample_size=settings.overview_sample_size)
    fake_retrieve.assert_not_called()


def test_overview_request_scoped_to_multiple_documents_falls_back_to_normal_retrieval():
    """Which of several scoped documents to summarize is ambiguous -
    fall back to ordinary retrieval rather than guessing one."""
    chunks = [RetrievedChunk(text="content", source_file="a.pdf", page_number=1, score=0.9)]

    with (
        _mock_overview([]) as fake_overview,
        _mock_retrieve(chunks) as fake_retrieve,
        _mock_no_followups(),
        _mock_llm(output_text="An answer."),
    ):
        rag_chain.ask("Summarize these", source_files=["a.pdf", "b.pdf"])

    fake_overview.assert_not_called()
    fake_retrieve.assert_called_once()


def test_overview_request_with_no_matching_filename_falls_back_to_normal_retrieval():
    chunks = [RetrievedChunk(text="content", source_file="a.pdf", page_number=1, score=0.9)]

    with (
        _mock_indexed_files(["a.pdf", "b.pdf"]),
        _mock_overview([]) as fake_overview,
        _mock_retrieve(chunks) as fake_retrieve,
        _mock_no_followups(),
        _mock_llm(output_text="An answer."),
    ):
        rag_chain.ask("Please give me a summary")

    fake_overview.assert_not_called()
    fake_retrieve.assert_called_once()


def test_overview_path_falls_back_to_normal_retrieval_when_the_document_has_no_chunks():
    chunks = [RetrievedChunk(text="content", source_file="policy.pdf", page_number=1, score=0.9)]

    with (
        _mock_overview([]) as fake_overview,
        _mock_retrieve(chunks) as fake_retrieve,
        _mock_no_followups(),
        _mock_llm(output_text="An answer."),
    ):
        rag_chain.ask("Summarize this", source_files=["policy.pdf"])

    fake_overview.assert_called_once()
    fake_retrieve.assert_called_once()


def test_ordinary_fact_question_never_checks_the_indexed_file_list():
    """A plain fact question has no summarize/overview intent, so the
    (slightly more expensive) filename-matching path should never run."""
    chunks = [RetrievedChunk(text="content", source_file="a.pdf", page_number=1, score=0.9)]

    with (
        patch.object(rag_chain.retriever, "list_indexed_files", side_effect=AssertionError("should not be called")),
        _mock_retrieve(chunks),
        _mock_llm_sequence("An answer.", "A follow-up?"),
    ):
        rag_chain.ask("What is our vacation policy?")


# ---------------------------------------------------------------------------
# LLM failure handling
# ---------------------------------------------------------------------------


def test_openai_failure_raises_llm_generation_error():
    chunks = [RetrievedChunk(text="chunk", source_file="a.pdf", page_number=1, score=0.9)]

    with _mock_retrieve(chunks), _mock_llm(side_effect=OpenAIError("boom")), pytest.raises(LLMGenerationError):
        rag_chain.ask("A question")


def test_empty_llm_response_raises_llm_generation_error():
    chunks = [RetrievedChunk(text="chunk", source_file="a.pdf", page_number=1, score=0.9)]

    with _mock_retrieve(chunks), _mock_llm(output_text="   "), pytest.raises(LLMGenerationError):
        rag_chain.ask("A question")


# ---------------------------------------------------------------------------
# End-to-end through the /ask endpoint
# ---------------------------------------------------------------------------


def test_ask_endpoint_returns_answer_and_sources(client, user_headers):
    chunks = [RetrievedChunk(text="Employees get 20 days off.", source_file="hr-policy.pdf", page_number=5, score=0.9)]

    with _mock_retrieve(chunks), _mock_llm_sequence(
        "Employees get 20 days off.",
        "How is unused leave carried over?",
    ):
        response = client.post(
            "/ask",
            headers=user_headers,
            json={"question": "How much annual leave do employees get?"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Employees get 20 days off."
    assert body["sources"] == [
        {
            "source_file": "hr-policy.pdf",
            "page_number": 5,
            "score": 0.9,
            "text": "Employees get 20 days off.",
        }
    ]
    assert body["confidence"] == "high"
    assert body["followups"] == ["How is unused leave carried over?"]


# ---------------------------------------------------------------------------
# Scoping /ask to specific documents (source_files)
# ---------------------------------------------------------------------------


def test_ask_endpoint_scopes_retrieval_to_requested_source_files(client, user_headers, db, regular_user):
    db.add(
        Document(
            filename="hr-policy.pdf",
            file_type=".pdf",
            status=DocumentStatus.INDEXED,
            uploaded_by=regular_user.id,
        )
    )
    db.commit()

    chunks = [RetrievedChunk(text="Employees get 20 days off.", source_file="hr-policy.pdf", page_number=5, score=0.9)]

    with patch.object(rag_chain.retriever, "retrieve", return_value=chunks) as fake_retrieve, _mock_llm_sequence(
        "Employees get 20 days off.",
        "A follow-up?",
    ):
        response = client.post(
            "/ask",
            headers=user_headers,
            json={"question": "How much annual leave?", "source_files": ["hr-policy.pdf"]},
        )

    assert response.status_code == 200
    assert fake_retrieve.call_args_list[0].kwargs == {
        "query": "How much annual leave?",
        "top_k": None,
        "source_files": ["hr-policy.pdf"],
    }


def test_ask_endpoint_rejects_an_unknown_source_file(client, user_headers):
    response = client.post(
        "/ask",
        headers=user_headers,
        json={"question": "How much annual leave?", "source_files": ["does-not-exist.pdf"]},
    )

    assert response.status_code == 400
    assert "does-not-exist.pdf" in response.json()["detail"]


def test_ask_endpoint_rejects_a_document_that_exists_but_isnt_indexed(client, user_headers, db, regular_user):
    db.add(
        Document(
            filename="still-processing.pdf",
            file_type=".pdf",
            status=DocumentStatus.PROCESSING,
            uploaded_by=regular_user.id,
        )
    )
    db.commit()

    response = client.post(
        "/ask",
        headers=user_headers,
        json={"question": "A question", "source_files": ["still-processing.pdf"]},
    )

    assert response.status_code == 400
    assert "still-processing.pdf" in response.json()["detail"]


def test_ask_endpoint_with_no_source_files_is_unaffected(client, user_headers):
    """Omitting source_files entirely keeps today's unscoped behavior -
    no validation, no filter."""
    chunks = [RetrievedChunk(text="Employees get 20 days off.", source_file="hr-policy.pdf", page_number=5, score=0.9)]

    with patch.object(rag_chain.retriever, "retrieve", return_value=chunks) as fake_retrieve, _mock_llm_sequence(
        "Employees get 20 days off.",
        "A follow-up?",
    ):
        response = client.post(
            "/ask",
            headers=user_headers,
            json={"question": "How much annual leave?"},
        )

    assert response.status_code == 200
    assert fake_retrieve.call_args_list[0].kwargs == {
        "query": "How much annual leave?",
        "top_k": None,
        "source_files": None,
    }
