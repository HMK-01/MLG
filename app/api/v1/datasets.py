import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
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
from app.services.simulator import SimulationScenario, generate_simulated_dataframe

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


class SimulateDatasetRequest(BaseModel):
    schema_id: int
    name: str = Field(..., min_length=2, max_length=180)
    dataset_role: str = Field(default="current", min_length=2, max_length=40)
    baseline_dataset_id: int | None = None
    row_count: int = Field(default=200, ge=10, le=100_000)
    scenario: SimulationScenario = SimulationScenario.COVARIATE_SHIFT
    severity: float = Field(default=0.5, ge=0.0, le=1.0)
    random_seed: int = Field(default=42)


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


@router.get("", response_model=list[DatasetOut])
def list_datasets(
    workspace_id: int | None = None,
    schema_id: int | None = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[DatasetOut]:
    """List ingested and simulated datasets."""
    stmt = select(Dataset).order_by(Dataset.id.desc())
    if workspace_id is not None:
        stmt = stmt.where(Dataset.workspace_id == workspace_id)
    if schema_id is not None:
        stmt = stmt.where(Dataset.schema_id == schema_id)
    rows = db.scalars(stmt).all()
    return [_to_dataset_out(r) for r in rows]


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


@router.post("/simulate", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
def simulate_dataset(
    payload: SimulateDatasetRequest,
    db: Session = Depends(get_db),
    actor: User = Depends(
        require_roles(UserRole.ADMIN, UserRole.DATA_SCIENTIST, UserRole.ML_ENGINEER)
    ),
) -> DatasetOut:
    """Generate and persist a deterministic synthetic dataset for a given scenario."""
    schema_obj = db.get(SchemaDefinition, payload.schema_id)
    if schema_obj is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Schema {payload.schema_id} not found",
        )

    baseline_df: pd.DataFrame | None = None
    if payload.baseline_dataset_id is not None:
        baseline_ds = db.get(Dataset, payload.baseline_dataset_id)
        if baseline_ds is None or baseline_ds.schema_id != schema_obj.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Baseline dataset {payload.baseline_dataset_id} not found for schema",
            )
        baseline_path = Path(baseline_ds.file_path)
        if baseline_path.exists():
            baseline_df = pd.read_csv(baseline_path)

    columns_spec: dict[str, str] = json.loads(schema_obj.columns_json)
    sim_df = generate_simulated_dataframe(
        columns_spec=columns_spec,
        row_count=payload.row_count,
        scenario=payload.scenario,
        severity=payload.severity,
        random_seed=payload.random_seed,
        baseline_df=baseline_df,
        target_column=schema_obj.target_column,
        id_column=schema_obj.id_column,
        prediction_id_column=schema_obj.prediction_id_column,
        positive_class=schema_obj.positive_class,
    )

    raw_bytes = sim_df.to_csv(index=False).encode("utf-8")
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

    settings = get_settings()
    datasets_dir = Path(settings.data_dir) / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    safe_name = payload.name.strip().replace(" ", "_")
    stored_path = datasets_dir / f"{digest[:16]}_{safe_name}.csv"
    stored_path.write_bytes(raw_bytes)

    profile = build_dataset_profile(
        df=sim_df,
        columns_spec=columns_spec,
        target_column=schema_obj.target_column,
    )

    dataset = Dataset(
        workspace_id=schema_obj.workspace_id,
        schema_id=schema_obj.id,
        name=payload.name.strip(),
        dataset_role=payload.dataset_role.strip(),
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
        action="DATASET_SIMULATED",
        resource_type="dataset",
        resource_id=str(dataset.id),
        actor=actor,
        details={
            "name": dataset.name,
            "scenario": payload.scenario.value,
            "severity": payload.severity,
            "random_seed": payload.random_seed,
            "rows": dataset.row_count,
        },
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
