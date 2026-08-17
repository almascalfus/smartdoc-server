from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.core.config import settings

engine = create_engine(settings.database_url)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


class Base(DeclarativeBase):
    """Base class for all ORM models."""


def init_db() -> None:
    """Create all database tables that do not already exist."""
    from backend.db import (
        models,  # noqa: F401  (registers models on Base before create_all)
    )

    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session]:
    """Yield a database session for a single request, closing it afterward."""
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
