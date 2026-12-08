from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.audit import record_audit_event
from app.core.logging import setup_logging
from app.core.security import create_access_token, verify_password
from app.db.session import get_db
from app.models.core import User, UserRole

router = APIRouter(prefix="/auth", tags=["auth"])
logger = setup_logging()


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    email: str


class UserOut(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    workspace_id: int | None


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    """Authenticate user credentials and return a signed JWT."""
    stmt = select(User).where(User.email == payload.email.lower().strip())
    user = db.scalar(stmt)

    if user is None or not user.is_active or not verify_password(
        payload.password, user.hashed_password
    ):
        logger.warning(
            "Failed login attempt",
            extra={"extra_fields": {"email": payload.email, "action": "login_failed"}},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    token = create_access_token(subject=str(user.id), role=user.role)
    record_audit_event(
        db=db,
        action="USER_LOGIN",
        resource_type="user",
        resource_id=str(user.id),
        actor=user,
    )
    logger.info(
        "User logged in",
        extra={"extra_fields": {"user_id": user.id, "role": user.role}},
    )
    return TokenResponse(access_token=token, role=user.role, email=user.email)


@router.get("/me", response_model=UserOut)
def read_me(current_user: User = Depends(get_current_user)) -> UserOut:
    """Return profile of the currently authenticated user."""
    return UserOut(
        id=current_user.id,
        email=current_user.email,
        full_name=current_user.full_name,
        role=current_user.role,
        workspace_id=current_user.workspace_id,
    )


@router.get("/admin-check")
def admin_only_check(
    admin_user: User = Depends(require_roles(UserRole.ADMIN)),
) -> dict[str, str]:
    """Protected endpoint accessible only to ADMIN users."""
    return {"status": "ok", "admin_email": admin_user.email}
