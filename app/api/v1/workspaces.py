from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.audit import record_audit_event
from app.db.session import get_db
from app.models.core import User, UserRole, Workspace

router = APIRouter(prefix="/workspaces", tags=["workspaces"])


class WorkspaceCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    description: str | None = None


class WorkspaceOut(BaseModel):
    id: int
    name: str
    description: str | None


@router.post("", response_model=WorkspaceOut, status_code=status.HTTP_201_CREATED)
def create_workspace(
    payload: WorkspaceCreate,
    db: Session = Depends(get_db),
    admin_user: User = Depends(require_roles(UserRole.ADMIN)),
) -> WorkspaceOut:
    """Create a new workspace (ADMIN only)."""
    existing = db.scalar(select(Workspace).where(Workspace.name == payload.name.strip()))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Workspace '{payload.name}' already exists",
        )

    workspace = Workspace(name=payload.name.strip(), description=payload.description)
    db.add(workspace)
    db.commit()
    db.refresh(workspace)

    record_audit_event(
        db=db,
        action="WORKSPACE_CREATED",
        resource_type="workspace",
        resource_id=str(workspace.id),
        actor=admin_user,
        details={"name": workspace.name},
    )
    return WorkspaceOut(
        id=workspace.id,
        name=workspace.name,
        description=workspace.description,
    )


@router.get("", response_model=list[WorkspaceOut])
def list_workspaces(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[WorkspaceOut]:
    """List all workspaces for authenticated users."""
    workspaces = db.scalars(select(Workspace).order_by(Workspace.id)).all()
    return [
        WorkspaceOut(id=ws.id, name=ws.name, description=ws.description)
        for ws in workspaces
    ]
