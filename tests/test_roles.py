"""
Phase 6 - Role-based authorization tests.

Covers the exact matrix from Phase 3's business rule: only ADMIN can
upload/manage documents, USER can only ask questions, and neither works
without authentication at all.
"""

from unittest.mock import patch

from conftest import make_user

from backend.db.models import Document, DocumentStatus, UserRole
from backend.services.rag_chain import RAGResponse


def _upload_one_file(client, headers, filename="policy.txt"):
    return client.post(
        "/upload",
        headers=headers,
        files=[("files", (filename, b"some file content", "text/plain"))],
    )


def _fake_rag_response():
    return RAGResponse(answer="The policy says X.", sources=[], confidence="high", followups=[])


# ---------------------------------------------------------------------------
# USER
# ---------------------------------------------------------------------------


def test_user_can_ask(client, user_headers):
    with patch("backend.api.routes.rag_chain.ask", return_value=_fake_rag_response()):
        response = client.post("/ask", headers=user_headers, json={"question": "What is the policy?"})

    assert response.status_code == 200


def test_user_cannot_upload(client, user_headers, mock_ingest):
    response = _upload_one_file(client, user_headers)

    assert response.status_code == 403


def test_user_cannot_upload_a_replacement_for_an_existing_document(
    client, admin_headers, user_headers, mock_ingest
):
    """"Modifying" a document is done by re-uploading its filename - a
    USER must be blocked from that exactly like any other upload."""
    _upload_one_file(client, admin_headers, filename="policy.txt")

    response = _upload_one_file(client, user_headers, filename="policy.txt")

    assert response.status_code == 403


def test_user_cannot_delete_document(client, admin_headers, user_headers, mock_ingest, db):
    _upload_one_file(client, admin_headers)
    document = db.query(Document).filter(Document.filename == "policy.txt").first()

    response = client.delete(f"/documents/{document.id}", headers=user_headers)

    assert response.status_code == 403


# ---------------------------------------------------------------------------
# ADMIN
# ---------------------------------------------------------------------------


def test_admin_can_ask(client, admin_headers):
    with patch("backend.api.routes.rag_chain.ask", return_value=_fake_rag_response()):
        response = client.post("/ask", headers=admin_headers, json={"question": "What is the policy?"})

    assert response.status_code == 200


def test_admin_can_upload(client, admin_headers, mock_ingest):
    response = _upload_one_file(client, admin_headers)

    assert response.status_code == 200
    assert response.json()[0]["success"] is True


def test_admin_can_modify_an_existing_document_by_re_uploading_it(client, admin_headers, mock_ingest):
    _upload_one_file(client, admin_headers, filename="policy.txt")

    response = _upload_one_file(client, admin_headers, filename="policy.txt")

    assert response.status_code == 200
    assert "replaced" in response.json()[0]["message"].lower()


def test_admin_can_delete_document(client, admin_headers, mock_ingest, db):
    _upload_one_file(client, admin_headers)
    document = db.query(Document).filter(Document.filename == "policy.txt").first()

    response = client.delete(f"/documents/{document.id}", headers=admin_headers)

    assert response.status_code == 200


# ---------------------------------------------------------------------------
# Unauthenticated
# ---------------------------------------------------------------------------


def test_unauthenticated_cannot_ask(client):
    response = client.post("/ask", json={"question": "What is the policy?"})

    assert response.status_code == 401


def test_unauthenticated_cannot_upload(client, mock_ingest):
    response = _upload_one_file(client, headers={})

    assert response.status_code == 401


def test_unauthenticated_cannot_list_documents(client):
    response = client.get("/documents")

    assert response.status_code == 401


def test_unauthenticated_cannot_delete_document(client, db):
    owner = make_user(db, email="owner@example.com", role=UserRole.ADMIN)
    document = Document(
        filename="policy.txt",
        file_type=".txt",
        status=DocumentStatus.INDEXED,
        chunks_created=1,
        uploaded_by=owner.id,
    )
    db.add(document)
    db.commit()

    response = client.delete(f"/documents/{document.id}")

    assert response.status_code == 401
