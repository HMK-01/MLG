import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.audit import record_audit_event
from app.db.session import get_db
from app.models.core import User, UserRole
from app.models.ingestion import Dataset, SchemaDefinition
from app.models.monitoring import MonitoringRun
from app.services.drift import evaluate_drift_and_quality

router = APIRouter(prefix="/monitoring", tags=["monitoring"])


class MonitoringRunCreate(BaseModel):
    baseline_dataset_id: int
    current_dataset_id: int


class MonitoringRunOut(BaseModel):
    id: int
    workspace_id: int
    schema_id: int
    baseline_dataset_id: int
    current_dataset_id: int
    overall_status: str
    drifted_feature_count: int
    total_feature_count: int
    results: dict[str, Any]


def _to_run_out(run: MonitoringRun) -> MonitoringRunOut:
    return MonitoringRunOut(
        id=run.id,
        workspace_id=run.workspace_id,
        schema_id=run.schema_id,
        baseline_dataset_id=run.baseline_dataset_id,
        current_dataset_id=run.current_dataset_id,
        overall_status=run.overall_status,
        drifted_feature_count=run.drifted_feature_count,
        total_feature_count=run.total_feature_count,
        results=json.loads(run.results_json),
    )


@router.post("/runs", response_model=MonitoringRunOut, status_code=status.HTTP_201_CREATED)
def create_monitoring_run(
    payload: MonitoringRunCreate,
    db: Session = Depends(get_db),
    actor: User = Depends(
        require_roles(UserRole.ADMIN, UserRole.DATA_SCIENTIST, UserRole.ML_ENGINEER)
    ),
) -> MonitoringRunOut:
    """Run drift and data quality checks comparing a baseline and current dataset."""
    baseline_ds = db.get(Dataset, payload.baseline_dataset_id)
    if baseline_ds is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Baseline dataset {payload.baseline_dataset_id} not found",
        )

    current_ds = db.get(Dataset, payload.current_dataset_id)
    if current_ds is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Current dataset {payload.current_dataset_id} not found",
        )

    if baseline_ds.schema_id != current_ds.schema_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Baseline and current datasets must belong to the same schema",
        )

    schema_obj = db.get(SchemaDefinition, baseline_ds.schema_id)
    if schema_obj is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Schema {baseline_ds.schema_id} not found",
        )

    base_path = Path(baseline_ds.file_path)
    curr_path = Path(current_ds.file_path)
    if not base_path.exists() or not curr_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset CSV file missing on disk",
        )

    baseline_df = pd.read_csv(base_path)
    current_df = pd.read_csv(curr_path)
    columns_spec: dict[str, str] = json.loads(schema_obj.columns_json)

    results = evaluate_drift_and_quality(
        baseline_df=baseline_df,
        current_df=current_df,
        columns_spec=columns_spec,
        target_column=schema_obj.target_column,
    )

    run = MonitoringRun(
        workspace_id=baseline_ds.workspace_id,
        schema_id=baseline_ds.schema_id,
        baseline_dataset_id=baseline_ds.id,
        current_dataset_id=current_ds.id,
        overall_status=results["overall_status"],
        drifted_feature_count=results["drifted_feature_count"],
        total_feature_count=results["total_feature_count"],
        results_json=json.dumps(results),
        created_by=actor.id,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    record_audit_event(
        db=db,
        action="MONITORING_RUN_COMPLETED",
        resource_type="monitoring_run",
        resource_id=str(run.id),
        actor=actor,
        details={
            "baseline_dataset_id": baseline_ds.id,
            "current_dataset_id": current_ds.id,
            "overall_status": run.overall_status,
            "drifted_feature_count": run.drifted_feature_count,
        },
    )
    return _to_run_out(run)


@router.get("/runs", response_model=list[MonitoringRunOut])
def list_monitoring_runs(
    workspace_id: int | None = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[MonitoringRunOut]:
    """List persisted monitoring runs, optionally filtered by workspace."""
    stmt = select(MonitoringRun).order_by(MonitoringRun.id.desc())
    if workspace_id is not None:
        stmt = stmt.where(MonitoringRun.workspace_id == workspace_id)
    rows = db.scalars(stmt).all()
    return [_to_run_out(r) for r in rows]


@router.get("/runs/{run_id}", response_model=MonitoringRunOut)
def get_monitoring_run(
    run_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> MonitoringRunOut:
    """Retrieve a single monitoring run by ID."""
    run = db.get(MonitoringRun, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Monitoring run {run_id} not found",
        )
    return _to_run_out(run)
