import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.audit import record_audit_event
from app.core.config import get_settings
from app.db.session import get_db
from app.models.core import User, UserRole
from app.models.ingestion import Dataset, SchemaDefinition
from app.services.ingestion import (
    SchemaValidationError,
    build_dataset_profile,
    compute_sha256,
    parse_and_validate_csv,
)

router = APIRouter(prefix="/datasets", tags=["datasets"])


class DatasetOut(BaseModel):
    id: int
    workspace_id: int
    schema_id: int
    name: str
    dataset_role: str
    sha256: str
    row_count: int
    column_count: int
    idempotent_hit: bool = False
    profile: dict[str, Any]


def _to_dataset_out(ds: Dataset, idempotent_hit: bool = False) -> DatasetOut:
    return DatasetOut(
        id=ds.id,
        workspace_id=ds.workspace_id,
        schema_id=ds.schema_id,
        name=ds.name,
        dataset_role=ds.dataset_role,
        sha256=ds.sha256,
        row_count=ds.row_count,
        column_count=ds.column_count,
        idempotent_hit=idempotent_hit,
        profile=json.loads(ds.profile_json),
    )


@router.post("/upload", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    schema_id: int = Form(...),
    name: str = Form(...),
    dataset_role: str = Form("reference"),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    actor: User = Depends(
        require_roles(UserRole.ADMIN, UserRole.DATA_SCIENTIST, UserRole.ML_ENGINEER)
    ),
) -> DatasetOut:
    """Validate, idempotently store, and profile an uploaded CSV dataset."""
    schema_obj = db.get(SchemaDefinition, schema_id)
    if schema_obj is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Schema {schema_id} not found",
        )

    raw_bytes = await file.read()
    settings = get_settings()
    columns_spec: dict[str, str] = json.loads(schema_obj.columns_json)
    extra_cols = [
        schema_obj.target_column,
        schema_obj.id_column,
        schema_obj.prediction_id_column,
    ]

    try:
        df = parse_and_validate_csv(
            raw_bytes=raw_bytes,
            filename=file.filename or "upload.csv",
            columns_spec=columns_spec,
            required_extra_cols=extra_cols,
            max_bytes=settings.max_upload_bytes,
        )
    except SchemaValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": exc.code,
                "message": exc.message,
                "errors": exc.errors,
            },
        ) from exc

    digest = compute_sha256(raw_bytes)
    existing = db.scalar(
        select(Dataset).where(
            Dataset.workspace_id == schema_obj.workspace_id,
            Dataset.schema_id == schema_obj.id,
            Dataset.sha256 == digest,
        )
    )
    if existing is not None:
        return _to_dataset_out(existing, idempotent_hit=True)

    datasets_dir = Path(settings.data_dir) / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    stored_path = datasets_dir / f"{digest[:16]}_{Path(file.filename or 'data.csv').name}"
    stored_path.write_bytes(raw_bytes)

    profile = build_dataset_profile(
        df=df,
        columns_spec=columns_spec,
        target_column=schema_obj.target_column,
    )

    dataset = Dataset(
        workspace_id=schema_obj.workspace_id,
        schema_id=schema_obj.id,
        name=name.strip(),
        dataset_role=dataset_role.strip(),
        sha256=digest,
        file_path=str(stored_path),
        row_count=profile["row_count"],
        column_count=profile["column_count"],
        profile_json=json.dumps(profile),
        uploaded_by=actor.id,
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    record_audit_event(
        db=db,
        action="DATASET_UPLOADED",
        resource_type="dataset",
        resource_id=str(dataset.id),
        actor=actor,
        details={"name": dataset.name, "sha256": digest, "rows": dataset.row_count},
    )
    return _to_dataset_out(dataset, idempotent_hit=False)


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(
    dataset_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> DatasetOut:
    """Retrieve dataset metadata and statistical profile."""
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset {dataset_id} not found",
        )
    return _to_dataset_out(dataset)
