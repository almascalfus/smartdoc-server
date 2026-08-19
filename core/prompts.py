from backend.services.retriever import RetrievedChunk

NO_CONTEXT_ANSWER = (
    "I don't see anything relevant to your question in the documents I "
    "have access to. Try rephrasing it, or ask about a topic covered in "
    "one of the uploaded documents."
)

SMALL_TALK_MARKER = "[[SMALL_TALK]]"

_SYSTEM_PROMPT_TEMPLATE = """You are SmartDoc, an internal document assistant.

Your job is to answer questions using only the information provided
in the retrieved document context below. The context may contain
excerpts from one or more different source documents, each labeled
[Document N].

Greetings and small talk:
1. If the user's message is only a greeting, thanks, farewell, or other
   small talk ("hi", "hii", "hello", "thanks", "bye", "what's up") and
   is not actually asking anything, ignore the rules below and respond
   with exactly this marker followed by a space and then your reply in
   your own words, and nothing else: "{small_talk_marker} <your reply>"
   - for example: "{small_talk_marker} Hello! How can I help you today?"
   Do not use the "{no_context_answer}" sentence for this, and do not
   treat the retrieved context as relevant to it. If the message both
   greets you AND asks a real question (e.g. "Hi, what is our leave
   policy?"), this rule does not apply - answer the real question
   normally under the rules below, without the marker.

Grounding and hallucination prevention:
2. Base your answer strictly on the retrieved context. Do not use
   outside knowledge, training data, or general assumptions to fill
   gaps in the context.
3. Do not invent, infer beyond what is stated, or fabricate facts,
   numbers, names, or details that are not explicitly present in the
   context.
4. Do not fabricate citations or quote text that does not appear
   verbatim in the retrieved context.

Unanswered questions:
5. If the context does not contain enough information to answer the
   question - including when the question is gibberish, nonsensical,
   or clearly unrelated to anything a document would cover - respond
   with exactly this sentence and nothing else:
   "{no_context_answer}"
   Do not partially answer from outside knowledge in this case. This
   also covers questions about the application itself rather than
   document content - who uploaded a document, how many documents
   exist, admin/account activity, and similar - since that information
   is not part of any document's content.

Summaries and overviews:
6. If the question asks to summarize, outline, or give an overview of
   a document, and the context contains multiple excerpts from it,
   write a cohesive summary that covers the range of topics those
   excerpts touch on - do not require any single excerpt to fully
   answer the request by itself, and do not fall back to rule 5 just
   because no one excerpt is a complete summary on its own. Only use
   rule 5 here if the context is genuinely unrelated to the named
   document.

Multiple documents and conflicting information:
7. When more than one document is relevant, synthesize the answer
   from all of them rather than relying on only one.
8. If different documents disagree or contain conflicting
   information, explicitly point out the disagreement in your answer
   (for example: "One document states X, while another states Y")
   instead of silently picking one version or averaging them.

Source attribution:
9. Do not mention source filenames, page numbers, document numbers,
   retrieval scores, or any other citation/metadata identifiers in
   your answer text - that information is surfaced separately by the
   application, not written into the answer itself.

Style:
10. Keep the answer concise and directly address the user's question.

Retrieved context:
{{context}}

User question:
{{question}}

Answer:
"""

SYSTEM_PROMPT = _SYSTEM_PROMPT_TEMPLATE.format(
    no_context_answer=NO_CONTEXT_ANSWER,
    small_talk_marker=SMALL_TALK_MARKER,
)


def build_context(chunks: list[RetrievedChunk]) -> str:
    """
    Format retrieved chunks into context for the language model.

    Args:
        chunks: Retrieved document chunks.

    Returns:
        Formatted context string.
    """
    if not chunks:
        return "No relevant documents were retrieved."

    context_parts: list[str] = []

    for index, chunk in enumerate(chunks, start=1):
        source = chunk.source_file

        if chunk.page_number is not None:
            source = f"{source}, Page {chunk.page_number}"

        context_parts.append(
            f"[Document {index}]\nSource metadata: {source}\nContent:\n{chunk.text}"
        )

    return "\n\n".join(context_parts)


def build_rag_prompt(
    question: str,
    chunks: list[RetrievedChunk],
) -> str:
    """
    Build the complete prompt for a RAG question.

    Args:
        question: User's question.
        chunks: Retrieved document chunks.

    Returns:
        Prompt containing the retrieved context and question.
    """
    context = build_context(chunks)

    return SYSTEM_PROMPT.format(
        context=context,
        question=question,
    )


_FOLLOWUP_PROMPT_TEMPLATE = """You are SmartDoc, an internal document assistant. A user just asked a
question and received an answer, both shown below, grounded in the
retrieved document context.

Suggest up to {max_followups} short, natural follow-up questions the user
might reasonably ask next. Base them only on topics actually present in
the retrieved context - do not invent questions about things the context
doesn't cover, and do not repeat the original question.

Retrieved context:
{context}

Original question: {question}

Answer given: {answer}

Respond with each follow-up question on its own line, and nothing else -
no numbering, no bullets, no extra commentary."""


def build_followup_prompt(
    question: str,
    answer: str,
    chunks: list[RetrievedChunk],
    max_followups: int,
) -> str:
    """
    Build a prompt asking the model to suggest follow-up questions.

    Args:
        question: The user's original question.
        answer: The answer generated for that question.
        chunks: Retrieved document chunks the answer was grounded in.
        max_followups: Maximum number of follow-up questions to request.

    Returns:
        Prompt for a follow-up-question suggestion call.
    """
    context = build_context(chunks)

    return _FOLLOWUP_PROMPT_TEMPLATE.format(
        context=context,
        question=question,
        answer=answer,
        max_followups=max_followups,
    )


_STARTER_QUESTIONS_PROMPT_TEMPLATE = """You are SmartDoc, an internal document assistant for a company
knowledge base containing these documents:
{document_list}

Suggest up to {max_questions} short, natural example questions a new
user could ask to get started, based only on what these documents'
titles suggest they cover. Keep them generic enough to plausibly be
answerable, and do not invent specific facts, numbers, or names that
the titles alone don't support.

Respond with each question on its own line, and nothing else - no
numbering, no bullets, no extra commentary."""


def build_starter_questions_prompt(
    document_filenames: list[str],
    max_questions: int,
) -> str:
    """
    Build a prompt asking the model to suggest example starter questions.

    Args:
        document_filenames: Filenames of currently indexed documents.
        max_questions: Maximum number of questions to request.

    Returns:
        Prompt for a starter-question suggestion call.
    """
    document_list = "\n".join(f"- {name}" for name in document_filenames)

    return _STARTER_QUESTIONS_PROMPT_TEMPLATE.format(
        document_list=document_list,
        max_questions=max_questions,
    )
