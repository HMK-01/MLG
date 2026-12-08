import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when invoked via `python scripts/create_admin.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sqlalchemy import select  # noqa: E402

from app.core.audit import record_audit_event  # noqa: E402
from app.core.security import hash_password  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402
from app.models.core import User, UserRole, Workspace  # noqa: E402


def create_user(
    email: str,
    password: str,
    full_name: str,
    role: UserRole = UserRole.ADMIN,
    workspace_name: str = "Default Workspace",
) -> None:
    """Create a default workspace and bootstrap an initial user if not already present."""
    db = SessionLocal()
    try:
        workspace = db.scalar(select(Workspace).where(Workspace.name == workspace_name))
        if workspace is None:
            workspace = Workspace(
                name=workspace_name,
                description="Primary MLGuard monitoring workspace",
            )
            db.add(workspace)
            db.commit()
            db.refresh(workspace)

        normalized_email = email.lower().strip()
        existing = db.scalar(select(User).where(User.email == normalized_email))
        if existing is not None:
            print(f"User '{normalized_email}' already exists (role={existing.role}).")
            return

        user = User(
            email=normalized_email,
            full_name=full_name,
            hashed_password=hash_password(password),
            role=role.value,
            workspace_id=workspace.id,
        )
        db.add(user)
        db.commit()
        db.refresh(user)

        record_audit_event(
            db=db,
            action="USER_BOOTSTRAPPED",
            resource_type="user",
            resource_id=str(user.id),
            actor=user,
            details={"role": user.role, "workspace": workspace.name},
        )
        print(f"Created {user.role} user '{user.email}' in workspace '{workspace.name}'.")
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an MLGuard user.")
    parser.add_argument("--email", default="admin@example.com", help="User email")
    parser.add_argument("--password", default="AdminPass123!", help="User password")
    parser.add_argument("--name", default="MLGuard Admin", help="Full name")
    parser.add_argument(
        "--role",
        default="ADMIN",
        choices=[r.value for r in UserRole],
        help="User role",
    )
    args = parser.parse_args()
    create_user(
        email=args.email,
        password=args.password,
        full_name=args.name,
        role=UserRole(args.role),
    )


if __name__ == "__main__":
    main()
