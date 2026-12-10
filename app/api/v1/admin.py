import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import require_roles
from app.core.audit import record_audit_event
from app.core.security import hash_password
from app.db.session import get_db
from app.models.artifacts import UploadedArtifact
from app.models.core import AuditLog, User, UserRole

router = APIRouter(prefix="/admin", tags=["admin"])


class ArtifactOut(BaseModel):
    id: int
    artifact_type: str
    original_filename: str
    model_class_name: str | None
    sha256: str
    size_bytes: int
    uploaded_by_user_id: int | None
    created_at: str


class AdminUserOut(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    is_active: bool


class AdminUserCreate(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=6, max_length=128)
    role: str = Field(default=UserRole.VIEWER.value)


class AuditLogOut(BaseModel):
    id: int
    action: str
    resource_type: str
    resource_id: str | None
    actor_user_id: int | None
    details: dict[str, object]
    created_at: str


@router.get("/artifacts", response_model=list[ArtifactOut])
def list_uploaded_artifacts(
    db: Session = Depends(get_db),
    admin_user: User = Depends(require_roles(UserRole.ADMIN)),
) -> list[ArtifactOut]:
    """List uploaded models and CSVs in the admin's workspace."""
    stmt = (
        select(UploadedArtifact)
        .where(UploadedArtifact.workspace_id == admin_user.workspace_id)
        .order_by(UploadedArtifact.id.desc())
    )
    items = db.scalars(stmt).all()
    return [
        ArtifactOut(
            id=a.id,
            artifact_type=a.artifact_type,
            original_filename=a.original_filename,
            model_class_name=a.model_class_name,
            sha256=a.sha256,
            size_bytes=a.size_bytes,
            uploaded_by_user_id=a.uploaded_by_user_id,
            created_at=a.created_at.isoformat(),
        )
        for a in items
    ]


@router.delete("/artifacts/{artifact_id}", status_code=status.HTTP_200_OK)
def delete_uploaded_artifact(
    artifact_id: int,
    db: Session = Depends(get_db),
    admin_user: User = Depends(require_roles(UserRole.ADMIN)),
) -> dict[str, str]:
    """Delete a flagged or untrusted model/dataset from both database and disk."""
    artifact = db.get(UploadedArtifact, artifact_id)
    if artifact is None or artifact.workspace_id != admin_user.workspace_id:
        raise HTTPException(status_code=404, detail="Artifact not found.")

    file_path = Path(artifact.storage_path)
    if file_path.exists():
        file_path.unlink()

    fname = artifact.original_filename
    db.delete(artifact)
    db.commit()

    record_audit_event(
        db=db,
        action="ADMIN_DELETED_ARTIFACT",
        resource_type="uploaded_artifact",
        resource_id=str(artifact_id),
        actor=admin_user,
        details={"filename": fname},
    )
    return {"status": "deleted", "filename": fname}


@router.get("/users", response_model=list[AdminUserOut])
def list_workspace_users(
    db: Session = Depends(get_db),
    admin_user: User = Depends(require_roles(UserRole.ADMIN)),
) -> list[AdminUserOut]:
    """List all users in the workspace."""
    stmt = select(User).where(User.workspace_id == admin_user.workspace_id).order_by(User.id.asc())
    users = db.scalars(stmt).all()
    return [
        AdminUserOut(
            id=u.id,
            email=u.email,
            full_name=u.full_name,
            role=u.role,
            is_active=u.is_active,
        )
        for u in users
    ]


@router.post("/users", response_model=AdminUserOut, status_code=status.HTTP_201_CREATED)
def create_workspace_user(
    payload: AdminUserCreate,
    db: Session = Depends(get_db),
    admin_user: User = Depends(require_roles(UserRole.ADMIN)),
) -> AdminUserOut:
    """Create a new regular user or admin account."""
    clean_email = payload.email.lower().strip()
    existing = db.scalar(select(User).where(User.email == clean_email))
    if existing is not None:
        raise HTTPException(status_code=400, detail="Email is already registered.")

    allowed_roles = {UserRole.ADMIN.value, UserRole.VIEWER.value}
    role_val = payload.role if payload.role in allowed_roles else UserRole.VIEWER.value

    new_user = User(
        email=clean_email,
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
        role=role_val,
        workspace_id=admin_user.workspace_id,
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    record_audit_event(
        db=db,
        action="ADMIN_CREATED_USER",
        resource_type="user",
        resource_id=str(new_user.id),
        actor=admin_user,
        details={"email": new_user.email, "role": new_user.role},
    )
    return AdminUserOut(
        id=new_user.id,
        email=new_user.email,
        full_name=new_user.full_name,
        role=new_user.role,
        is_active=new_user.is_active,
    )


@router.get("/audit-logs", response_model=list[AuditLogOut])
def list_recent_audit_logs(
    db: Session = Depends(get_db),
    admin_user: User = Depends(require_roles(UserRole.ADMIN)),
) -> list[AuditLogOut]:
    """Return the 50 most recent audit log events for governance monitoring."""
    ws_user_ids = select(User.id).where(User.workspace_id == admin_user.workspace_id)
    stmt = (
        select(AuditLog)
        .where(AuditLog.actor_user_id.in_(ws_user_ids))
        .order_by(AuditLog.id.desc())
        .limit(50)
    )
    logs = db.scalars(stmt).all()
    results: list[AuditLogOut] = []
    for entry in logs:
        raw_details = getattr(entry, "details", None)
        parsed_details: dict[str, object] = {}
        if isinstance(raw_details, dict):
            parsed_details = raw_details
        elif isinstance(raw_details, str) and raw_details:
            try:
                loaded = json.loads(raw_details)
                if isinstance(loaded, dict):
                    parsed_details = loaded
            except json.JSONDecodeError:
                parsed_details = {"raw": raw_details}

        results.append(
            AuditLogOut(
                id=entry.id,
                action=entry.action,
                resource_type=entry.resource_type,
                resource_id=entry.resource_id,
                actor_user_id=entry.actor_user_id,
                details=parsed_details,
                created_at=entry.created_at.isoformat(),
            )
        )
    return results