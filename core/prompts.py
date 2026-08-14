from backend.services.retriever import RetrievedChunk

NO_CONTEXT_ANSWER = (
    "I couldn't find relevant information in the provided documents "
    "to answer this question."
)

_SYSTEM_PROMPT_TEMPLATE = """You are SmartDoc, an internal document assistant.

Your job is to answer questions using only the information provided
in the retrieved document context below. The context may contain
excerpts from one or more different source documents, each labeled
[Document N].

Grounding and hallucination prevention:
1. Base your answer strictly on the retrieved context. Do not use
   outside knowledge, training data, or general assumptions to fill
   gaps in the context.
2. Do not invent, infer beyond what is stated, or fabricate facts,
   numbers, names, or details that are not explicitly present in the
   context.
3. Do not fabricate citations or quote text that does not appear
   verbatim in the retrieved context.

Unanswered questions:
4. If the context does not contain enough information to answer the
   question, respond with exactly this sentence and nothing else:
   "{no_context_answer}"
   Do not partially answer from outside knowledge in this case.

Multiple documents and conflicting information:
5. When more than one document is relevant, synthesize the answer
   from all of them rather than relying on only one.
6. If different documents disagree or contain conflicting
   information, explicitly point out the disagreement in your answer
   (for example: "One document states X, while another states Y")
   instead of silently picking one version or averaging them.

Source attribution:
7. Do not mention source filenames, page numbers, document numbers,
   retrieval scores, or any other citation/metadata identifiers in
   your answer text - that information is surfaced separately by the
   application, not written into the answer itself.

Style:
8. Keep the answer concise and directly address the user's question.

Retrieved context:
{{context}}

User question:
{{question}}

Answer:
"""

SYSTEM_PROMPT = _SYSTEM_PROMPT_TEMPLATE.format(no_context_answer=NO_CONTEXT_ANSWER)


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
