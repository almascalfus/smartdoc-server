"""
Phase 6 - Document management tests.

Covers the /upload, /documents, /documents/{id}, and DELETE /documents/{id}
endpoints from Phases 4 and 5: file-type handling, duplicate/replace
behavior, and role-based visibility.

Ingestion itself is faked via the `mock_ingest` fixture (see conftest.py) -
these tests are about the endpoints' own logic, not pdfplumber/LibreOffice/
the embedding model, which were already exercised manually in earlier
phases.
"""

from backend.db.models import Document, DocumentStatus


def _upload(client, headers, filename, content=b"some file content"):
    return client.post(
        "/upload",
        headers=headers,
        files=[("files", (filename, content, "application/octet-stream"))],
    )


def _upload_many(client, headers, filenames):
    files = [("files", (name, b"some file content", "application/octet-stream")) for name in filenames]
    return client.post("/upload", headers=headers, files=files)


# ---------------------------------------------------------------------------
# Valid uploads, per supported file type
# ---------------------------------------------------------------------------


def test_upload_valid_pdf(client, admin_headers, mock_ingest, db):
    response = _upload(client, admin_headers, "manual.pdf")

    assert response.status_code == 200
    body = response.json()[0]
    assert body["success"] is True
    assert body["chunks_created"] == 3

    document = db.query(Document).filter(Document.filename == "manual.pdf").first()
    assert document.file_type == ".pdf"
    assert document.status == DocumentStatus.INDEXED


def test_upload_valid_docx(client, admin_headers, mock_ingest, db):
    response = _upload(client, admin_headers, "manual.docx")

    assert response.status_code == 200
    assert response.json()[0]["success"] is True

    document = db.query(Document).filter(Document.filename == "manual.docx").first()
    assert document.file_type == ".docx"
    assert document.status == DocumentStatus.INDEXED


def test_upload_valid_txt(client, admin_headers, mock_ingest, db):
    response = _upload(client, admin_headers, "manual.txt")

    assert response.status_code == 200
    assert response.json()[0]["success"] is True

    document = db.query(Document).filter(Document.filename == "manual.txt").first()
    assert document.file_type == ".txt"
    assert document.status == DocumentStatus.INDEXED


def test_upload_valid_xlsx(client, admin_headers, mock_ingest, db):
    response = _upload(client, admin_headers, "manual.xlsx")

    assert response.status_code == 200
    assert response.json()[0]["success"] is True

    document = db.query(Document).filter(Document.filename == "manual.xlsx").first()
    assert document.file_type == ".xlsx"
    assert document.status == DocumentStatus.INDEXED


def test_upload_valid_pptx(client, admin_headers, mock_ingest, db):
    response = _upload(client, admin_headers, "manual.pptx")

    assert response.status_code == 200
    assert response.json()[0]["success"] is True

    document = db.query(Document).filter(Document.filename == "manual.pptx").first()
    assert document.file_type == ".pptx"
    assert document.status == DocumentStatus.INDEXED


# ---------------------------------------------------------------------------
# Invalid uploads
# ---------------------------------------------------------------------------


def test_upload_unsupported_extension_is_rejected(client, admin_headers, mock_ingest, db):
    response = _upload(client, admin_headers, "installer.exe")

    assert response.status_code == 400
    # Rejected before ingestion ever ran, so no metadata row was created.
    assert db.query(Document).filter(Document.filename == "installer.exe").first() is None


def test_upload_file_that_fails_ingestion_is_reported_and_marked_failed(
    client, admin_headers, mock_ingest, db
):
    """`mock_ingest` simulates ingestion_service.ingest() raising
    ValueError (its real behavior for a file with no extractable text)
    for any filename containing "empty"."""
    response = _upload(client, admin_headers, "empty.txt")

    assert response.status_code == 200  # the batch request itself is valid
    body = response.json()[0]
    assert body["success"] is False
    assert "No text could be extracted" in body["message"]

    document = db.query(Document).filter(Document.filename == "empty.txt").first()
    assert document.status == DocumentStatus.FAILED
    assert document.chunks_created == 0


# ---------------------------------------------------------------------------
# Multiple files / duplicates
# ---------------------------------------------------------------------------


def test_upload_multiple_files(client, admin_headers, mock_ingest, db):
    response = _upload_many(client, admin_headers, ["a.txt", "b.pdf", "c.docx"])

    assert response.status_code == 200
    results = response.json()
    assert len(results) == 3
    assert all(r["success"] for r in results)
    assert db.query(Document).count() == 3


def test_uploading_an_existing_filename_replaces_it(client, admin_headers, mock_ingest, db):
    first = _upload(client, admin_headers, "policy.txt")
    assert "uploaded and indexed" in first.json()[0]["message"].lower()

    second = _upload(client, admin_headers, "policy.txt")
    assert second.status_code == 200
    assert "replaced" in second.json()[0]["message"].lower()

    # Exactly one Document row for this filename - never a duplicate.
    matching = db.query(Document).filter(Document.filename == "policy.txt").all()
    assert len(matching) == 1


def test_upload_records_the_actual_byte_size_of_the_file(client, admin_headers, mock_ingest, db):
    content = b"a" * 1234
    response = _upload(client, admin_headers, "sized.txt", content=content)

    assert response.status_code == 200

    document = db.query(Document).filter(Document.filename == "sized.txt").first()
    assert document.file_size == len(content)
    assert response.json()[0]["success"] is True


def test_reuploading_a_filename_with_different_content_updates_its_recorded_size(
    client, admin_headers, mock_ingest, db
):
    _upload(client, admin_headers, "policy.txt", content=b"short")
    _upload(client, admin_headers, "policy.txt", content=b"a much longer replacement file body")

    document = db.query(Document).filter(Document.filename == "policy.txt").first()
    assert document.file_size == len(b"a much longer replacement file body")


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------


def test_listed_documents_include_file_size(client, admin_headers, admin_user, db):
    db.add_all(
        [
            Document(
                filename="a.txt",
                file_type=".txt",
                status=DocumentStatus.INDEXED,
                chunks_created=1,
                file_size=4096,
                uploaded_by=admin_user.id,
            ),
        ]
    )
    db.commit()

    response = client.get("/documents", headers=admin_headers)

    assert response.status_code == 200
    assert response.json()[0]["file_size"] == 4096


def test_admin_sees_all_document_statuses(client, admin_headers, admin_user, db):
    db.add_all(
        [
            Document(filename="a.txt", file_type=".txt", status=DocumentStatus.INDEXED, chunks_created=1, uploaded_by=admin_user.id),
            Document(filename="b.txt", file_type=".txt", status=DocumentStatus.FAILED, chunks_created=0, uploaded_by=admin_user.id),
            Document(filename="c.txt", file_type=".txt", status=DocumentStatus.PROCESSING, chunks_created=0, uploaded_by=admin_user.id),
        ]
    )
    db.commit()

    response = client.get("/documents", headers=admin_headers)

    assert response.status_code == 200
    assert len(response.json()) == 3


def test_user_sees_only_indexed_documents(client, user_headers, admin_user, db):
    db.add_all(
        [
            Document(filename="a.txt", file_type=".txt", status=DocumentStatus.INDEXED, chunks_created=1, uploaded_by=admin_user.id),
            Document(filename="b.txt", file_type=".txt", status=DocumentStatus.FAILED, chunks_created=0, uploaded_by=admin_user.id),
            Document(filename="c.txt", file_type=".txt", status=DocumentStatus.PROCESSING, chunks_created=0, uploaded_by=admin_user.id),
        ]
    )
    db.commit()

    response = client.get("/documents", headers=user_headers)

    assert response.status_code == 200
    results = response.json()
    assert len(results) == 1
    assert results[0]["filename"] == "a.txt"


# ---------------------------------------------------------------------------
# Get by id
# ---------------------------------------------------------------------------


def test_admin_can_get_a_non_indexed_document_by_id(client, admin_headers, admin_user, db):
    document = Document(filename="broken.txt", file_type=".txt", status=DocumentStatus.FAILED, chunks_created=0, uploaded_by=admin_user.id)
    db.add(document)
    db.commit()

    response = client.get(f"/documents/{document.id}", headers=admin_headers)

    assert response.status_code == 200


def test_user_gets_404_for_a_non_indexed_document(client, user_headers, admin_user, db):
    document = Document(filename="broken.txt", file_type=".txt", status=DocumentStatus.FAILED, chunks_created=0, uploaded_by=admin_user.id)
    db.add(document)
    db.commit()

    response = client.get(f"/documents/{document.id}", headers=user_headers)

    assert response.status_code == 404


def test_get_nonexistent_document_returns_404(client, admin_headers):
    response = client.get("/documents/999999", headers=admin_headers)

    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Viewing the original file
# ---------------------------------------------------------------------------


def test_admin_can_view_the_original_file(client, admin_headers, mock_ingest, db):
    file_bytes = b"This is the raw content of the uploaded file."
    _upload(client, admin_headers, "view-me.txt", content=file_bytes)
    document = db.query(Document).filter(Document.filename == "view-me.txt").first()

    response = client.get(f"/documents/{document.id}/file", headers=admin_headers)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "inline" in response.headers["content-disposition"]
    assert response.content == file_bytes


def test_user_cannot_view_the_original_file(client, admin_headers, user_headers, mock_ingest, db):
    _upload(client, admin_headers, "view-me.txt")
    document = db.query(Document).filter(Document.filename == "view-me.txt").first()

    response = client.get(f"/documents/{document.id}/file", headers=user_headers)

    assert response.status_code == 403


def test_view_nonexistent_document_returns_404(client, admin_headers):
    response = client.get("/documents/999999/file", headers=admin_headers)

    assert response.status_code == 404


def test_viewing_xlsx_returns_rendered_html(client, admin_headers, mock_ingest, db, monkeypatch):
    """XLSX has no browser-native viewer, so the endpoint converts it to
    an HTML table (see backend/services/document_preview.py) rather than
    serving the raw file - the raw bytes here are a fake, since real
    conversion is covered separately in test_document_preview.py."""
    from backend.api import routes

    monkeypatch.setattr(routes, "render_xlsx_html", lambda path: "<html>fake table</html>")

    _upload(client, admin_headers, "manual.xlsx")
    document = db.query(Document).filter(Document.filename == "manual.xlsx").first()

    response = client.get(f"/documents/{document.id}/file", headers=admin_headers)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.text == "<html>fake table</html>"


def test_viewing_pptx_returns_converted_pdf(client, admin_headers, mock_ingest, db, monkeypatch):
    """PPTX has no browser-native viewer either, so the endpoint converts
    it to PDF (via the same LibreOffice conversion ingestion already
    uses) rather than serving the raw file - real conversion is covered
    separately in test_document_preview.py."""
    from backend.api import routes

    monkeypatch.setattr(routes, "convert_pptx_to_pdf_bytes", lambda path: b"%PDF-fake-bytes")

    _upload(client, admin_headers, "manual.pptx")
    document = db.query(Document).filter(Document.filename == "manual.pptx").first()

    response = client.get(f"/documents/{document.id}/file", headers=admin_headers)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert "inline" in response.headers["content-disposition"]
    assert response.content == b"%PDF-fake-bytes"


# ---------------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------------


def test_delete_document_removes_metadata(client, admin_headers, mock_ingest, db):
    _upload(client, admin_headers, "policy.txt")
    document = db.query(Document).filter(Document.filename == "policy.txt").first()

    response = client.delete(f"/documents/{document.id}", headers=admin_headers)

    assert response.status_code == 200
    assert db.query(Document).filter(Document.filename == "policy.txt").first() is None


def test_delete_nonexistent_document_returns_404(client, admin_headers):
    response = client.delete("/documents/999999", headers=admin_headers)

    assert response.status_code == 404
