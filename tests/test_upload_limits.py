"""
Phase 6 - Upload limit tests (Phase 5's safeguards).

Each test monkeypatches the relevant setting down to a small value so the
test itself can stay small and fast, rather than depending on whatever
the real MAX_* default happens to be. What's under test is that the
limit is enforced, not what the default number is.
"""

from backend.core.config import settings


def _files(count, size_bytes=10):
    return [
        ("files", (f"file{i}.txt", b"x" * size_bytes, "text/plain"))
        for i in range(count)
    ]


def test_too_many_files_is_rejected(client, admin_headers, mock_ingest, monkeypatch):
    monkeypatch.setattr(settings, "max_files_per_upload", 2)

    response = client.post("/upload", headers=admin_headers, files=_files(3))

    assert response.status_code == 400
    assert "too many files" in response.json()["detail"].lower()


def test_file_over_the_per_file_limit_is_rejected(client, admin_headers, mock_ingest, monkeypatch):
    monkeypatch.setattr(settings, "max_file_size_mb", 0.001)  # ~1048 bytes

    response = client.post("/upload", headers=admin_headers, files=_files(1, size_bytes=5000))

    assert response.status_code == 413
    assert "too large" in response.json()["detail"].lower()


def test_total_batch_over_the_limit_is_rejected(client, admin_headers, mock_ingest, monkeypatch):
    monkeypatch.setattr(settings, "max_file_size_mb", 1)  # each file alone is fine
    monkeypatch.setattr(settings, "max_total_upload_size_mb", 0.002)  # ~2096 bytes total

    response = client.post("/upload", headers=admin_headers, files=_files(3, size_bytes=1000))

    assert response.status_code == 413
    assert "total upload size" in response.json()["detail"].lower()


def test_uploads_within_all_limits_succeed(client, admin_headers, mock_ingest, monkeypatch):
    monkeypatch.setattr(settings, "max_files_per_upload", 5)
    monkeypatch.setattr(settings, "max_file_size_mb", 1)
    monkeypatch.setattr(settings, "max_total_upload_size_mb", 5)

    response = client.post("/upload", headers=admin_headers, files=_files(3, size_bytes=1000))

    assert response.status_code == 200
    assert all(r["success"] for r in response.json())
