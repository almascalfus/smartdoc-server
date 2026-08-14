from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Request body for asking a question."""

    question: str = Field(
        ...,
        min_length=1,
        description="Question to ask about the uploaded documents.",
    )

class Source(BaseModel):
    """Citation information for a retrieved document chunk."""

    source_file: str
    page_number: int | None = None

class AskResponse(BaseModel):
    """Response returned by the question-answering endpoint."""

    answer: str
    sources: list[Source]

class UploadResponse(BaseModel):
    """Response returned after document ingestion."""

    filename: str
    chunks_created: int
    success: bool
    message: str
