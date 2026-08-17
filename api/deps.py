import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from backend.core.security import decode_access_token
from backend.db.database import get_db
from backend.db.models import User, UserRole

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    """
    Resolve the logged-in user from the request's Bearer JWT.

    This is the one place token-checking logic lives - every protected
    endpoint just depends on this function instead of repeating the
    "extract token -> decode -> look up user" steps itself.

    Raises:
        HTTPException: 401 if the token is missing/invalid/expired, the
            user no longer exists, or the account has been deactivated.
    """
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = decode_access_token(token)
    except jwt.InvalidTokenError:
        raise unauthorized from None

    user_id = payload.get("sub")

    if user_id is None:
        raise unauthorized

    user = db.query(User).filter(User.id == int(user_id)).first()

    if user is None:
        raise unauthorized

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="This account has been deactivated.",
        )

    return user


def require_admin(
    current_user: User = Depends(get_current_user),
) -> User:
    """
    Allow only ADMIN users through.

    Runs get_current_user first, so an invalid/missing token still
    correctly produces 401 - this only adds the role check on top,
    producing 403 for a valid but non-admin user.
    """
    if current_user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This action requires admin privileges.",
        )

    return current_user
