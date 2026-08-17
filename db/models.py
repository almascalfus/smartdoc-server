import enum
from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String
from sqlalchemy import Enum as SAEnum
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.database import Base


class UserRole(str, enum.Enum):
    """Role assigned to a user account.

    Only ADMIN and USER exist. Public registration always assigns USER -
    admin accounts are created separately (not through this phase's work).
    """

    ADMIN = "admin"
    USER = "user"


class User(Base):
    """A registered user account."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    email: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
    )

    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)

    role: Mapped[UserRole] = mapped_column(
        SAEnum(UserRole, name="user_role"),
        default=UserRole.USER,
        nullable=False,
    )

    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )


class DocumentStatus(str, enum.Enum):
    """Lifecycle status of an uploaded document.

    Everything today happens synchronously inside the /upload request (no
    background queue yet), so in practice a document moves straight from
    UPLOADED to PROCESSING to INDEXED/FAILED within the same request. The
    states still matter for figuring out what went wrong, though - a
    document stuck on PROCESSING (server crashed mid-request) or FAILED
    is a document /ask should not be citing.
    """

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class Document(Base):
    """Metadata for a document in the company knowledge base.

    This is metadata only - the actual text chunks and embeddings live in
    Milvus (see backend/services/milvus_store.py), keyed by `source_file`.
    `filename` here is exactly that `source_file` value, so a Document row
    always has a reliable way to find (and delete) its own vectors.
    """

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    filename: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
    )

    file_type: Mapped[str] = mapped_column(String(20), nullable=False)

    status: Mapped[DocumentStatus] = mapped_column(
        SAEnum(DocumentStatus, name="document_status"),
        default=DocumentStatus.UPLOADED,
        nullable=False,
    )

    chunks_created: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    uploaded_by: Mapped[int] = mapped_column(
        ForeignKey("users.id"),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        nullable=False,
    )
