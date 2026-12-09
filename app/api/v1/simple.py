from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.audit import record_audit_event
from app.db.session import get_db
from app.models.core import User, UserRole
from app.services.simple_advisor import run_simple_analysis

router = APIRouter(prefix="/simple", tags=["simple"])


class SimpleAnalyzeResponse(BaseModel):
    health_status: str
    headline: str
    baseline_rows: int
    current_rows: int
    target_column: str | None
    model_used: bool
    performance: dict[str, Any] | None
    changing_factors: list[dict[str, Any]]
    improvement_suggestions: list[str]
    technical_details: dict[str, Any]


@router.post("/analyze", response_model=SimpleAnalyzeResponse)
async def analyze_simple_workflow(
    baseline_file: UploadFile = File(...),
    new_file: UploadFile = File(...),
    model_file: UploadFile | None = File(None),
    target_column: str | None = Form(None),
    db: Session = Depends(get_db),
    actor: User = Depends(get_current_user),
) -> SimpleAnalyzeResponse:
    """Beginner-friendly 1-step analysis: upload baseline CSV, new CSV, and optional ML model."""
    if model_file is not None and actor.role == UserRole.VIEWER.value:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="VIEWER role cannot upload executable model files; upload CSVs only.",
        )

    baseline_bytes = await baseline_file.read()
    new_bytes = await new_file.read()
    model_bytes = await model_file.read() if model_file is not None else None

    try:
        report = run_simple_analysis(
            baseline_bytes=baseline_bytes,
            current_bytes=new_bytes,
            model_bytes=model_bytes,
            target_column=target_column,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    record_audit_event(
        db=db,
        action="SIMPLE_ANALYSIS_COMPLETED",
        resource_type="simple_analysis",
        resource_id=baseline_file.filename or "baseline.csv",
        actor=actor,
        details={
            "health_status": report["health_status"],
            "model_used": report["model_used"],
            "factors_changed": len(report["changing_factors"]),
        },
    )
    return SimpleAnalyzeResponse(**report)