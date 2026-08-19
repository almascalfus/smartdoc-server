from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field

from backend.db.models import DocumentStatus, UserRole


class AskRequest(BaseModel):
    """Request body for asking a question."""

    question: str = Field(
        ...,
        min_length=1,
        description="Question to ask about the uploaded documents.",
    )
    source_files: list[str] | None = Field(
        default=None,
        description="Restrict retrieval to these document filenames. "
        "Omit or null to search every indexed document.",
    )

class Source(BaseModel):
    """Citation information for a retrieved document chunk."""

    source_file: str
    page_number: int | None = None
    score: float = Field(
        ...,
        description="Cosine similarity score between the question and this "
        "chunk, in [0, 1]. Higher means a stronger match.",
    )
    text: str = Field(
        ...,
        description="The actual retrieved passage this citation is based "
        "on, so the UI can show the source excerpt behind it rather than "
        "just its filename/page.",
    )

class AskResponse(BaseModel):
    """Response returned by the question-answering endpoint."""

    answer: str
    sources: list[Source]
    confidence: Literal["high", "medium", "low"] | None = Field(
        default=None,
        description="How well the retrieved context grounds this answer. "
        "'low' means the match was weak or nothing relevant was found - "
        "treat the answer as an unconfirmed best guess. null means no "
        "document grounding was attempted at all (e.g. a greeting).",
    )
    followups: list[str] = Field(
        default_factory=list,
        description="Suggested follow-up questions related to this answer. "
        "Empty when the answer wasn't grounded in any retrieved source.",
    )

class SuggestedQuestionsResponse(BaseModel):
    """Example questions to help a user get started, before asking anything."""

    questions: list[str]

class UploadResponse(BaseModel):
    """Response returned after document ingestion."""

    filename: str
    chunks_created: int
    success: bool
    message: str

class UserCreate(BaseModel):
    """Request body for registering a new user.

    Deliberately has no `role` field - public registration can never
    assign a role, so there is nothing here for a client to set even by
    mistake. New accounts always come out as UserRole.USER.
    """

    email: EmailStr
    password: str = Field(
        ...,
        min_length=8,
        max_length=72,
        description="Password, 8-72 characters.",
    )

class UserResponse(BaseModel):
    """Response returned for a user account. Never includes the password."""

    id: int
    email: EmailStr
    role: UserRole
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}

class Token(BaseModel):
    """JWT access token returned after a successful login."""

    access_token: str
    token_type: str = "bearer"

class DocumentResponse(BaseModel):
    """Metadata for a document in the company knowledge base."""

    id: int
    filename: str
    file_type: str
    status: DocumentStatus
    chunks_created: int
    file_size: int
    uploaded_by: int
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}
