from datetime import UTC, datetime, timedelta

import bcrypt
import jwt

from backend.core.config import settings

_MAX_PASSWORD_BYTES = 72


def hash_password(password: str) -> str:
    """
    Hash a plaintext password for storage.

    Passwords must never be stored in plaintext - only this hash.

    Raises:
        ValueError: If the password is longer than bcrypt supports.
    """
    password_bytes = password.encode("utf-8")

    if len(password_bytes) > _MAX_PASSWORD_BYTES:
        raise ValueError(
            f"Password must be at most {_MAX_PASSWORD_BYTES} bytes long."
        )

    hashed = bcrypt.hashpw(password_bytes, bcrypt.gensalt())

    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Check a plaintext password against a stored bcrypt hash."""
    return bcrypt.checkpw(
        plain_password.encode("utf-8"),
        hashed_password.encode("utf-8"),
    )


def create_access_token(user_id: int, role: str) -> str:
    """
    Create a signed JWT access token for a logged-in user.

    The token carries just enough to identify the caller on later
    requests: `sub` (the user id) and `role`, plus an expiry (`exp`).
    """
    expires_at = datetime.now(UTC) + timedelta(
        minutes=settings.access_token_expire_minutes
    )

    payload = {
        "sub": str(user_id),
        "role": role,
        "exp": expires_at,
    }

    return jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )


def decode_access_token(token: str) -> dict:
    """
    Decode and validate a JWT access token.

    Raises:
        jwt.InvalidTokenError: If the token is malformed, expired, or its
            signature doesn't match (this is the base class for all of
            PyJWT's decode errors, so catching it covers every case).
    """
    return jwt.decode(
        token,
        settings.jwt_secret_key,
        algorithms=[settings.jwt_algorithm],
    )
