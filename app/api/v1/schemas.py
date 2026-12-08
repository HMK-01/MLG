import json

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.audit import record_audit_event
from app.db.session import get_db
from app.models.core import User, UserRole, Workspace
from app.models.ingestion import SchemaDefinition
from app.services.ingestion import ALLOWED_LOGICAL_TYPES

router = APIRouter(prefix="/schemas", tags=["schemas"])


class SchemaCreate(BaseModel):
    workspace_id: int
    name: str = Field(..., min_length=2, max_length=120)
    version: int = Field(default=1, ge=1)
    columns: dict[str, str] = Field(..., min_length=1)
    target_column: str | None = None
    id_column: str | None = None
    prediction_id_column: str | None = None
    positive_class: str | None = None

    @field_validator("columns")
    @classmethod
    def validate_column_types(cls, cols: dict[str, str]) -> dict[str, str]:
        normalized: dict[str, str] = {}
        for col_name, col_type in cols.items():
            clean_type = col_type.strip().lower()
            if clean_type not in ALLOWED_LOGICAL_TYPES:
                raise ValueError(
                    f"Unsupported column type '{col_type}' for '{col_name}'. "
                    f"Allowed: {sorted(ALLOWED_LOGICAL_TYPES)}"
                )
            normalized[col_name.strip()] = clean_type
        return normalized


class SchemaOut(BaseModel):
    id: int
    workspace_id: int
    name: str
    version: int
    columns: dict[str, str]
    target_column: str | None
    id_column: str | None
    prediction_id_column: str | None
    positive_class: str | None


def _to_schema_out(schema_obj: SchemaDefinition) -> SchemaOut:
    return SchemaOut(
        id=schema_obj.id,
        workspace_id=schema_obj.workspace_id,
        name=schema_obj.name,
        version=schema_obj.version,
        columns=json.loads(schema_obj.columns_json),
        target_column=schema_obj.target_column,
        id_column=schema_obj.id_column,
        prediction_id_column=schema_obj.prediction_id_column,
        positive_class=schema_obj.positive_class,
    )


@router.post("", response_model=SchemaOut, status_code=status.HTTP_201_CREATED)
def register_schema(
    payload: SchemaCreate,
    db: Session = Depends(get_db),
    actor: User = Depends(
        require_roles(UserRole.ADMIN, UserRole.DATA_SCIENTIST, UserRole.ML_ENGINEER)
    ),
) -> SchemaOut:
    """Register a versioned dataset schema."""
    ws = db.get(Workspace, payload.workspace_id)
    if ws is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace {payload.workspace_id} not found",
        )

    existing = db.scalar(
        select(SchemaDefinition).where(
            SchemaDefinition.workspace_id == payload.workspace_id,
            SchemaDefinition.name == payload.name.strip(),
            SchemaDefinition.version == payload.version,
        )
    )
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Schema '{payload.name}' v{payload.version} already exists in workspace",
        )

    schema_obj = SchemaDefinition(
        workspace_id=payload.workspace_id,
        name=payload.name.strip(),
        version=payload.version,
        columns_json=json.dumps(payload.columns),
        target_column=payload.target_column,
        id_column=payload.id_column,
        prediction_id_column=payload.prediction_id_column,
        positive_class=payload.positive_class,
        created_by=actor.id,
    )
    db.add(schema_obj)
    db.commit()
    db.refresh(schema_obj)

    record_audit_event(
        db=db,
        action="SCHEMA_REGISTERED",
        resource_type="schema",
        resource_id=str(schema_obj.id),
        actor=actor,
        details={"name": schema_obj.name, "version": schema_obj.version},
    )
    return _to_schema_out(schema_obj)


@router.get("", response_model=list[SchemaOut])
def list_schemas(
    workspace_id: int | None = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[SchemaOut]:
    """List registered schemas, optionally filtered by workspace."""
    stmt = select(SchemaDefinition).order_by(SchemaDefinition.id)
    if workspace_id is not None:
        stmt = stmt.where(SchemaDefinition.workspace_id == workspace_id)
    rows = db.scalars(stmt).all()
    return [_to_schema_out(r) for r in rows]
