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
from app.services.performance import (
    build_root_cause_explanation,
    evaluate_model_performance,
)

router = APIRouter(prefix="/monitoring", tags=["monitoring"])


class MonitoringRunCreate(BaseModel):
    baseline_dataset_id: int
    current_dataset_id: int
    prediction_column: str | None = None
    ground_truth_dataset_id: int | None = None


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


def _status_rank(s: str) -> int:
    return {"OK": 0, "WARN": 1, "CRITICAL": 2}.get(s, 0)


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
    """Run drift, quality, optional performance, and root-cause checks."""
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

    if payload.prediction_column:
        if not schema_obj.target_column:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Schema has no target_column configured for performance evaluation",
            )

        gt_df: pd.DataFrame | None = None
        if payload.ground_truth_dataset_id is not None:
            gt_ds = db.get(Dataset, payload.ground_truth_dataset_id)
            if gt_ds is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Ground-truth dataset {payload.ground_truth_dataset_id} not found",
                )
            gt_path = Path(gt_ds.file_path)
            if not gt_path.exists():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Ground-truth CSV file missing on disk",
                )
            gt_df = pd.read_csv(gt_path)

        join_key = schema_obj.prediction_id_column or schema_obj.id_column
        try:
            perf_result = evaluate_model_performance(
                baseline_df=baseline_df,
                current_df=current_df,
                target_column=schema_obj.target_column,
                prediction_column=payload.prediction_column,
                positive_class=schema_obj.positive_class or "1",
                join_key=join_key,
                ground_truth_df=gt_df,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

        results["performance"] = perf_result
        if _status_rank(perf_result["status"]) > _status_rank(results["overall_status"]):
            results["overall_status"] = perf_result["status"]
        if perf_result["status"] != "OK":
            results["findings"].append(
                f"Model performance status is {perf_result['status']} "
                f"(F1 delta={perf_result['f1_delta']:+.3f}, "
                f"Brier delta={perf_result['brier_delta']:+.3f})."
            )

    results["explainability"] = build_root_cause_explanation(results)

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
