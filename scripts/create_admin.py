"""
One-off script to create the first ADMIN account.

There is no API endpoint for this, on purpose - /auth/register can only
ever create USER accounts. Run this manually, once, to bootstrap the
first admin. After that, admins can be promoted through the database
directly (or a future admin-management endpoint).

Usage:
    uv run python -m backend.scripts.create_admin
"""

import getpass

from backend.core.security import hash_password
from backend.db.database import SessionLocal, init_db
from backend.db.models import User, UserRole


def main() -> None:
    init_db()

    email = input("Admin email: ").strip()
    password = getpass.getpass("Admin password: ")  # not echoed to the terminal

    db = SessionLocal()

    try:
        if db.query(User).filter(User.email == email).first() is not None:
            print(f"A user with email {email} already exists.")
            return

        admin = User(
            email=email,
            hashed_password=hash_password(password),
            role=UserRole.ADMIN,
        )

        db.add(admin)
        db.commit()

        print(f"Admin account created: {email}")

    finally:
        db.close()


if __name__ == "__main__":
    main()
