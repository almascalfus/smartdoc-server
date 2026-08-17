"""
Phase 6 - Authentication tests.

Covers registration, login, and /auth/me: the endpoints from Phase 1/2
that every other protected endpoint ultimately relies on.
"""

from conftest import auth_headers, make_user

from backend.db.models import UserRole


def test_register_user(client):
    response = client.post(
        "/auth/register",
        json={"email": "new-user@example.com", "password": "testpassword123"},
    )

    assert response.status_code == 200

    body = response.json()
    assert body["email"] == "new-user@example.com"
    assert body["role"] == "user"
    assert body["is_active"] is True
    assert "password" not in body
    assert "hashed_password" not in body


def test_register_can_never_create_an_admin(client, db):
    """Public registration always creates a USER, even if a client tries
    to sneak a `role` field into the request body."""
    response = client.post(
        "/auth/register",
        json={
            "email": "sneaky@example.com",
            "password": "testpassword123",
            "role": "admin",
        },
    )

    assert response.status_code == 200
    assert response.json()["role"] == "user"


def test_register_duplicate_email(client):
    payload = {"email": "duplicate@example.com", "password": "testpassword123"}

    first = client.post("/auth/register", json=payload)
    assert first.status_code == 200

    second = client.post("/auth/register", json=payload)
    assert second.status_code == 409


def test_login_with_valid_password(client):
    client.post(
        "/auth/register",
        json={"email": "login-ok@example.com", "password": "correct-password"},
    )

    response = client.post(
        "/auth/login",
        data={"username": "login-ok@example.com", "password": "correct-password"},
    )

    assert response.status_code == 200

    body = response.json()
    assert body["token_type"] == "bearer"
    assert len(body["access_token"]) > 0


def test_login_with_invalid_password(client):
    client.post(
        "/auth/register",
        json={"email": "login-bad@example.com", "password": "correct-password"},
    )

    response = client.post(
        "/auth/login",
        data={"username": "login-bad@example.com", "password": "wrong-password"},
    )

    assert response.status_code == 401


def test_login_with_unknown_email(client):
    response = client.post(
        "/auth/login",
        data={"username": "no-such-user@example.com", "password": "whatever123"},
    )

    assert response.status_code == 401


def test_login_inactive_user(client, db):
    make_user(db, email="inactive@example.com", password="testpassword123", is_active=False)

    response = client.post(
        "/auth/login",
        data={"username": "inactive@example.com", "password": "testpassword123"},
    )

    assert response.status_code == 401


def test_me_with_valid_token(client, regular_user):
    response = client.get("/auth/me", headers=auth_headers(regular_user))

    assert response.status_code == 200
    assert response.json()["email"] == regular_user.email


def test_me_without_token(client):
    response = client.get("/auth/me")

    assert response.status_code == 401


def test_me_with_invalid_jwt(client):
    response = client.get(
        "/auth/me",
        headers={"Authorization": "Bearer this.is.not-a-valid-jwt"},
    )

    assert response.status_code == 401


def test_me_rejects_a_token_for_a_deleted_user(client, db):
    """A token stays cryptographically valid after its user is deleted,
    but get_current_user must still refuse it."""
    user = make_user(db, email="temp@example.com")
    headers = auth_headers(user)

    db.delete(user)
    db.commit()

    response = client.get("/auth/me", headers=headers)

    assert response.status_code == 401


def test_me_rejects_a_token_for_a_deactivated_user(client, db):
    """A token issued while the account was active must stop working
    once the account is deactivated - get_current_user checks is_active
    on every request, not just at login."""
    user = make_user(db, email="will-be-deactivated@example.com", role=UserRole.USER)
    headers = auth_headers(user)

    user.is_active = False
    db.commit()

    response = client.get("/auth/me", headers=headers)

    assert response.status_code == 401
