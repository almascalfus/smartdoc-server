from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from backend.api.deps import get_current_user
from backend.api.schemas import Token, UserCreate, UserResponse
from backend.core.security import create_access_token, hash_password, verify_password
from backend.db.database import get_db
from backend.db.models import User, UserRole

router = APIRouter()

@router.post(
    "/auth/register",
    response_model=UserResponse,
    tags=["Auth"],
)
def register_user(
    user_in: UserCreate,
    db: Session = Depends(get_db),
) -> User:
    """Register a new user account. Always created with the USER role."""
    existing_user = db.query(User).filter(User.email == user_in.email).first()

    if existing_user is not None:
        raise HTTPException(
            status_code=409,
            detail="A user with this email already exists.",
        )

    try:
        hashed_password = hash_password(user_in.password)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    user = User(
        email=user_in.email,
        hashed_password=hashed_password,
        role=UserRole.USER,
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user

@router.post(
    "/auth/login",
    response_model=Token,
    tags=["Auth"],
)
def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
) -> Token:
    """Verify email/password and return a JWT access token."""
    invalid_credentials = HTTPException(
        status_code=401,
        detail="Incorrect email or password.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    user = db.query(User).filter(User.email == form_data.username).first()

    if user is None or not verify_password(form_data.password, user.hashed_password):
        raise invalid_credentials

    if not user.is_active:
        raise HTTPException(
            status_code=401,
            detail="This account has been deactivated.",
        )

    access_token = create_access_token(user_id=user.id, role=user.role.value)

    return Token(access_token=access_token)


@router.get(
    "/auth/me",
    response_model=UserResponse,
    tags=["Auth"],
)
def get_me(
    current_user: User = Depends(get_current_user),
) -> User:
    """Return the currently authenticated user's information."""
    return current_user
