"""
Shared pytest setup for the whole test suite.

Everything in this file runs before any test module is imported, which
matters a lot here: `Settings()`, the SQLAlchemy engine, and the Milvus
client are all created once, at import time, by the application modules
themselves. Overriding configuration through environment variables -
rather than editing `.env` - is what lets the test suite point at its own
database and its own Milvus file instead of the real ones the dev server
uses.
"""

import os

# Same fix as backend/main.py, and for the same reason: this project
# transitively imports both PyTorch (via sentence-transformers) and Arrow
# (via pymilvus), and each bundles its own OpenMP runtime. Loading both in
# one process can segfault (confirmed during earlier development). This
# must be set before those libraries are imported anywhere below.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import tempfile

# A separate Postgres database for tests, so test data never touches the
# real `smartdoc` database. Create it once with:
#   psql "postgresql://<superuser>@localhost:5432/postgres" \
#       -c "CREATE DATABASE smartdoc_test OWNER smartdoc;"
os.environ["DATABASE_URL"] = (
    "postgresql+psycopg://smartdoc:smartdoc@localhost:5432/smartdoc_test"
)

# A throwaway Milvus Lite file per test run, so tests never open the same
# file the dev server has locked, and never leave test vectors behind in
# the real one.
_TEST_MILVUS_DIR = tempfile.mkdtemp(prefix="smartdoc_test_milvus_")
os.environ["MILVUS_DB_PATH"] = os.path.join(_TEST_MILVUS_DIR, "test_milvus.db")

# Real values are never needed: OpenAI is always mocked in tests (see
# test_rag.py), and the JWT secret only has to be *some* string. Using
# `setdefault` means a real `.env` is still honored if present, but the
# suite does not require one to run.
os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-a-real-key")
os.environ.setdefault("JWT_SECRET_KEY", "test-only-jwt-secret-do-not-use-in-prod")

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.security import create_access_token, hash_password
from backend.db.database import Base, SessionLocal, engine, get_db
from backend.db.models import Document, User, UserRole
from backend.main import app

# Create the test database's tables once for the whole test session.
Base.metadata.create_all(bind=engine)


def _override_get_db():
    """Give every request the same test-database session factory uses."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = _override_get_db


@pytest.fixture(autouse=True)
def _empty_database():
    """
    Start every test with empty `users` and `documents` tables.

    Simpler than per-test transactions/rollbacks, and easy to reason
    about: whatever a test creates, the next test never sees it.
    """
    db = SessionLocal()
    try:
        db.query(Document).delete()
        db.query(User).delete()
        db.commit()
    finally:
        db.close()

    yield


@pytest.fixture()
def client():
    """A FastAPI test client wired to the test database."""
    return TestClient(app)


@pytest.fixture()
def db():
    """A plain database session, for tests that set up or inspect data directly."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def make_user(
    db,
    email: str = "user@example.com",
    password: str = "testpassword123",
    role: UserRole = UserRole.USER,
    is_active: bool = True,
) -> User:
    """Insert a user directly into the database, bypassing the API."""
    user = User(
        email=email,
        hashed_password=hash_password(password),
        role=role,
        is_active=is_active,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@pytest.fixture()
def regular_user(db) -> User:
    return make_user(db, email="user@example.com", role=UserRole.USER)


@pytest.fixture()
def admin_user(db) -> User:
    return make_user(db, email="admin@example.com", role=UserRole.ADMIN)


def auth_headers(user: User) -> dict[str, str]:
    """
    Build an Authorization header for a user, without going through
    POST /auth/login.

    Login itself (password checking, inactive-account handling, ...) is
    tested directly in test_auth.py. Everywhere else, tests just need a
    valid token for a given user as quickly as possible.
    """
    token = create_access_token(user_id=user.id, role=user.role.value)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def user_headers(regular_user) -> dict[str, str]:
    return auth_headers(regular_user)


@pytest.fixture()
def admin_headers(admin_user) -> dict[str, str]:
    return auth_headers(admin_user)


@pytest.fixture()
def mock_ingest(monkeypatch):
    """
    Replace the real ingestion pipeline with a fast, deterministic fake.

    Real ingestion loads the file (pdfplumber/LibreOffice/python-docx),
    chunks it, and calls the real embedding model and Milvus - already
    exercised for real in earlier phases' manual testing. These tests
    are about the /upload *endpoint's* own logic (validation, the
    Document row's lifecycle, per-file error handling), so the
    ingestion step itself is faked here rather than mocking Milvus and
    the embedding model separately.

    A filename containing "empty" or "invalid" simulates the real
    failure ingestion_service.ingest() raises when no text/chunks can
    be produced from a file - so tests can exercise that failure path
    without needing an actually-broken file.
    """
    from backend.services.ingestion import IngestionResult, ingestion_service

    def fake_ingest(file_path):
        name = Path(file_path).name

        if "empty" in name or "invalid" in name:
            raise ValueError(f"No text could be extracted from document: {name}")

        return IngestionResult(filename=name, chunks_created=3)

    monkeypatch.setattr(ingestion_service, "ingest", fake_ingest)
    return fake_ingest
